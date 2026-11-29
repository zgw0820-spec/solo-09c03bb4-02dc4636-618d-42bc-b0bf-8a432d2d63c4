"""组批推理编排。

每个专家对应一个 ExpertWorker：
- 拥有独立的有界等候队列（容量 queue_max）；
- 单消费者任务，同一时刻该专家只推理一个批次（asyncio.Lock 再兜底）；
- 可暂停/恢复：暂停期间不再启动新批次，已入队样本保留；
- 各专家互不阻塞，某个专家暂停不影响其他专家出分；
- 每个专家只留存最近 N 个**成功的线上批次**（N=ONLINE_BATCH_RETENTION），
  供缺陷分数复算按原批、原输入顺序重跑。复算批次本身不计数、不留存。

Orchestrator 负责门控路由与受理规则：
- 每条向量交给门控权重最高的两个专家；
- 两个目标队列都有空位才受理，样本在两边同时入队；
- 任一队列满则整体拒绝（两边都不入队），返回忙；
- 两个专家都出分后按归一化权重合成最终缺陷分数；
- 复算按已出最终分的样本号受理，全局一次只跑一轮。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import (
    Awaitable,
    Callable,
    Deque,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from .config import settings
from .models import ExpertPool, GateDecision

logger = logging.getLogger("qc_scheduler")

ScoreCallback = Callable[[str, int, float, str], Awaitable[None]]


@dataclass
class QueueItem:
    sample_id: str
    vector: np.ndarray


@dataclass(frozen=True)
class RetainedBatch:
    """一条成功的线上批次快照，用于复算时按原顺序重跑。"""

    batch_id: str
    expert_id: int
    sample_ids: Tuple[str, ...]
    vectors: Tuple[np.ndarray, ...]
    scores: Tuple[float, ...]

    def as_public(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "expert_id": self.expert_id,
            "sample_ids": list(self.sample_ids),
            "scores": list(self.scores),
        }


@dataclass
class _SampleRecord:
    sample_id: str
    vector: np.ndarray
    selected_experts: List[int]
    normalized_weights: Dict[int, float]
    raw_weights: Dict[int, float]
    scores: Dict[int, float] = field(default_factory=dict)
    # 每个专家出分时所在的线上批次号，即使批次后来被淘汰也能指出缺的是哪一批
    expert_batch_ids: Dict[int, str] = field(default_factory=dict)
    status: str = "queued"
    detail: Optional[str] = None
    final_score: Optional[float] = None
    reinspect: Optional[bool] = None


@dataclass
class _RecalcState:
    recalc_id: str
    sample_id: str
    status: str  # running / completed / failed / cancelled
    online_final_score: Optional[float] = None
    normalized_weights: Dict[int, float] = field(default_factory=dict)
    results: Optional[dict] = None
    detail: Optional[str] = None

    def as_public(self) -> dict:
        return {
            "recalc_id": self.recalc_id,
            "sample_id": self.sample_id,
            "status": self.status,
            "online_final_score": self.online_final_score,
            "results": self.results,
            "detail": self.detail,
        }


class ExpertWorker:
    """单个专家的组批推理工作线程（协程）。"""

    def __init__(
        self,
        expert_id: int,
        pool: ExpertPool,
        executor: ThreadPoolExecutor,
        on_score: ScoreCallback,
        batch_size: int,
        queue_max: int,
        linger_seconds: float,
        inference_delay_seconds: float = 0.0,
        retain_batches: int = 0,
    ) -> None:
        self.expert_id = expert_id
        self._pool = pool
        self._executor = executor
        self._on_score = on_score
        self._batch_size = batch_size
        self._inference_delay = inference_delay_seconds
        self._retain_batches = max(0, retain_batches)
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue(maxsize=queue_max)
        self._infer_lock = asyncio.Lock()
        # 复算互斥：同一专家同时只跑一轮复算（全局本就只受理一轮）
        self._recalc_lock = asyncio.Lock()
        # 运行信号：set=运行中，clear=已暂停
        self._running = asyncio.Event()
        self._running.set()
        self._task: Optional[asyncio.Task[None]] = None
        self._linger = linger_seconds
        self._online_running_batch = False
        self._recalc_running_batch = False
        # 已被消费者取走、但尚未推理完的线上样本数（复算开始前必须清零）
        self._inflight_online = 0
        self._total_batches = 0
        self._total_samples = 0
        self._batch_seq = 0
        self._retained: Deque[RetainedBatch] = deque()

    @property
    def queue_max(self) -> int:
        return self._queue.maxsize

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    @property
    def running_batch(self) -> bool:
        return self._online_running_batch or self._recalc_running_batch

    def has_free_slot(self) -> bool:
        return self._queue.qsize() < self._queue.maxsize

    def try_enqueue(self, item: QueueItem) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._running.clear()
            logger.info("expert %s paused", self.expert_id)
        else:
            self._running.set()
            logger.info("expert %s resumed", self.expert_id)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._consume(), name=f"expert-{self.expert_id}")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def stats(self) -> Dict[str, object]:
        return {
            "expert_id": self.expert_id,
            "paused": self.paused,
            "queue_depth": self._queue.qsize(),
            "queue_max": self._queue.maxsize,
            "batch_size": self._batch_size,
            "running_batch": self.running_batch,
            "total_batches": self._total_batches,
            "total_samples": self._total_samples,
            "retained_batches": len(self._retained),
            "retained_batch_ids": [b.batch_id for b in self._retained],
        }

    # ---------- 留存批次查询 ----------

    def retained_batches(self) -> List[RetainedBatch]:
        return list(self._retained)

    def get_retained_batch(self, batch_id: Optional[str]) -> Optional[RetainedBatch]:
        if batch_id is None:
            return None
        for batch in self._retained:
            if batch.batch_id == batch_id:
                return batch
        return None

    # ---------- 线上消费 ----------

    async def _consume(self) -> None:
        while True:
            # 1) 阻塞等待第一条样本
            first = await self._queue.get()
            self._inflight_online += 1
            items: List[QueueItem] = [first]
            try:
                # 2) 暂停期间不启动新批次，已入队样本保留
                await self._running.wait()
                # 3) 短暂等候以凑成一批（不超过 batch_size）
                if self._linger > 0:
                    await asyncio.sleep(self._linger)
                while len(items) < self._batch_size:
                    try:
                        items.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                # 4) 同一时刻该专家只跑一批
                self._online_running_batch = True
                try:
                    async with self._infer_lock:
                        if self._inference_delay > 0:
                            # 模拟模型推理耗时，便于在测试中观察排队与忙状态
                            await asyncio.sleep(self._inference_delay)
                        vectors = [it.vector for it in items]
                        scores = await asyncio.get_running_loop().run_in_executor(
                            self._executor, self._pool.infer, self.expert_id, vectors
                        )
                finally:
                    self._online_running_batch = False

                # 5) 只有成功的线上批次才计数、留存
                self._batch_seq += 1
                batch_id = f"E{self.expert_id}-B{self._batch_seq:04d}"
                self._total_batches += 1
                self._total_samples += len(items)
                self._retain_batch(batch_id, items, scores)
                # 6) 逐条回调上报分数（带批次号）
                for item, score in zip(items, scores):
                    await self._on_score(
                        item.sample_id, self.expert_id, float(score), batch_id
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("expert %s batch failed", self.expert_id)
            finally:
                self._inflight_online -= 1
                for _ in items:
                    self._queue.task_done()

    def _retain_batch(
        self, batch_id: str, items: Sequence[QueueItem], scores: Sequence[float]
    ) -> None:
        if self._retain_batches <= 0:
            return
        batch = RetainedBatch(
            batch_id=batch_id,
            expert_id=self.expert_id,
            sample_ids=tuple(it.sample_id for it in items),
            vectors=tuple(np.array(it.vector, copy=True) for it in items),
            scores=tuple(float(s) for s in scores),
        )
        self._retained.append(batch)
        while len(self._retained) > self._retain_batches:
            evicted = self._retained.popleft()
            logger.info(
                "expert %s evicted retained batch %s (keep %s)",
                self.expert_id,
                evicted.batch_id,
                self._retain_batches,
            )

    # ---------- 复算执行 ----------

    async def run_recalc(self, vectors: Sequence[np.ndarray]) -> List[float]:
        """按给定顺序重跑一组向量，返回与输入顺序一致的分数。

        - 遵守暂停：暂停期间不开始新的复算批次；
        - 遵守单批限制：按 batch_size 切块，每块一次推理；
        - 先处理等候中的线上样本：等到线上队列清空、且没有线上批次在跑才开始；
        - 复算不写入线上计数、不产生留存批次。
        """
        pending = [np.array(v, copy=True) for v in vectors]
        results: List[float] = []
        async with self._recalc_lock:
            await self._wait_online_idle()
            for start in range(0, len(pending), self._batch_size):
                chunk = pending[start : start + self._batch_size]
                # 暂停时在此等待，恢复后再继续
                await self._running.wait()
                self._recalc_running_batch = True
                try:
                    async with self._infer_lock:
                        if self._inference_delay > 0:
                            await asyncio.sleep(self._inference_delay)
                        scores = await asyncio.get_running_loop().run_in_executor(
                            self._executor, self._pool.infer, self.expert_id, chunk
                        )
                finally:
                    self._recalc_running_batch = False
                results.extend(float(s) for s in scores)
        return results

    async def _wait_online_idle(self) -> None:
        """等待线上队列与在途线上批次全部处理完；暂停时也等待恢复。"""
        while self.queue_depth > 0 or self._inflight_online > 0 or self.running_batch:
            await asyncio.sleep(0.002)
        await self._running.wait()


class Orchestrator:
    """门控路由 + 双队列受理 + 分数合成 + 单轮复算。"""

    def __init__(
        self,
        batch_size: Optional[int] = None,
        queue_max: Optional[int] = None,
        linger_seconds: Optional[float] = None,
        inference_delay_seconds: Optional[float] = None,
        retain_batches: Optional[int] = None,
    ) -> None:
        self._pool = ExpertPool()
        # 每个专家最多一个批次在跑，线程池容量与专家数相同
        self._executor = ThreadPoolExecutor(
            max_workers=self._pool.expert_count, thread_name_prefix="expert-infer"
        )
        self._records: Dict[str, _SampleRecord] = {}
        # 受理锁：保证“检查两个队列空位 + 双边入队”是原子操作
        self._admission_lock = asyncio.Lock()
        # 复算受理锁：保证“查忙 + 校验原批 + 登记任务”是原子操作
        self._recalc_admission_lock = asyncio.Lock()
        self._recalc_states: Dict[str, _RecalcState] = {}
        self._active_recalc_id: Optional[str] = None
        self._recalc_task: Optional[asyncio.Task[None]] = None
        retention = (
            settings.online_batch_retention
            if retain_batches is None
            else retain_batches
        )
        linger = (
            settings.batch_linger_ms / 1000.0
            if linger_seconds is None
            else linger_seconds
        )
        delay = (
            settings.inference_delay_ms / 1000.0
            if inference_delay_seconds is None
            else inference_delay_seconds
        )
        self._workers: List[ExpertWorker] = [
            ExpertWorker(
                expert_id=i,
                pool=self._pool,
                executor=self._executor,
                on_score=self._on_score,
                batch_size=settings.batch_size if batch_size is None else batch_size,
                queue_max=settings.queue_max if queue_max is None else queue_max,
                linger_seconds=linger,
                inference_delay_seconds=delay,
                retain_batches=retention,
            )
            for i in range(self._pool.expert_count)
        ]

    @property
    def pool(self) -> ExpertPool:
        return self._pool

    @property
    def workers(self) -> List[ExpertWorker]:
        return list(self._workers)

    def worker(self, expert_id: int) -> ExpertWorker:
        return self._workers[expert_id]

    async def start(self) -> None:
        for worker in self._workers:
            worker.start()
        logger.info(
            "orchestrator started: %s experts, batch_size=%s, queue_max=%s, retention=%s",
            len(self._workers),
            settings.batch_size,
            settings.queue_max,
            settings.online_batch_retention,
        )

    async def stop(self) -> None:
        if self._recalc_task is not None and not self._recalc_task.done():
            self._recalc_task.cancel()
            try:
                await self._recalc_task
            except asyncio.CancelledError:
                pass
        for worker in self._workers:
            await worker.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def submit(self, vector: np.ndarray) -> Tuple[bool, dict]:
        """提交一条向量。

        返回 (是否受理, 内容字典)。拒绝时两边队列都不会入队。
        """
        decision: GateDecision = self._pool.route(vector)
        selected = list(decision.selected_experts)
        targets = [self._workers[i] for i in selected]

        async with self._admission_lock:
            busy = [w.expert_id for w in targets if not w.has_free_slot()]
            if busy:
                return False, {
                    "detail": "目标专家队列已满，样本被拒收（两边均未入队）",
                    "busy_experts": busy,
                    "selected_experts": selected,
                }

            sample_id = uuid.uuid4().hex
            record = _SampleRecord(
                sample_id=sample_id,
                vector=vector,
                selected_experts=selected,
                normalized_weights={
                    selected[0]: decision.normalized_weights[0],
                    selected[1]: decision.normalized_weights[1],
                },
                raw_weights={
                    selected[0]: decision.raw_weights[0],
                    selected[1]: decision.raw_weights[1],
                },
            )
            self._records[sample_id] = record

            # 锁内已确认两边都有空位，put_nowait 不会失败
            for worker in targets:
                ok = worker.try_enqueue(QueueItem(sample_id, vector))
                assert ok, "admission lock 保证入队不会失败"

            queue_positions = {
                str(w.expert_id): w.queue_depth for w in targets
            }
            return True, {
                "sample_id": sample_id,
                "status": record.status,
                "selected_experts": [
                    {
                        "expert_id": expert_id,
                        "raw_weight": record.raw_weights[expert_id],
                        "normalized_weight": record.normalized_weights[expert_id],
                    }
                    for expert_id in selected
                ],
                "queue_positions": queue_positions,
            }

    async def _on_score(
        self, sample_id: str, expert_id: int, score: float, batch_id: str
    ) -> None:
        record = self._records.get(sample_id)
        if record is None:  # 理论上不会发生
            return
        record.scores[expert_id] = score
        record.expert_batch_ids[expert_id] = batch_id
        if record.status == "queued":
            record.status = "processing"
        if len(record.scores) == len(record.selected_experts):
            final_score = sum(
                record.normalized_weights[e] * record.scores[e]
                for e in record.selected_experts
            )
            record.final_score = float(final_score)
            record.reinspect = final_score >= settings.reinspect_threshold
            record.status = "completed"
            logger.info(
                "sample %s completed final_score=%.4f reinspect=%s",
                sample_id,
                final_score,
                record.reinspect,
            )

    def get_status(self, sample_id: str) -> Optional[dict]:
        record = self._records.get(sample_id)
        if record is None:
            return None
        return {
            "sample_id": record.sample_id,
            "status": record.status,
            "selected_experts": list(record.selected_experts),
            "expert_scores": [
                {
                    "expert_id": expert_id,
                    "score": record.scores.get(expert_id),
                    "normalized_weight": record.normalized_weights[expert_id],
                    "done": expert_id in record.scores,
                }
                for expert_id in record.selected_experts
            ],
            "final_score": record.final_score,
            "reinspect": record.reinspect,
            "detail": record.detail,
        }

    def set_paused(self, expert_id: int, paused: bool) -> None:
        self._workers[expert_id].set_paused(paused)

    def expert_statuses(self) -> List[dict]:
        return [w.stats() for w in self._workers]

    def expert_batches(self, expert_id: int) -> List[dict]:
        """该专家当前可查的留存线上批次（按时间先后）。"""
        return [b.as_public() for b in self._workers[expert_id].retained_batches()]

    # ---------- 复算 ----------

    async def submit_recalc(self, sample_id: str) -> Tuple[bool, dict, str]:
        """受理一轮复算。

        返回 (是否受理, 内容, 原因)。原因为 busy / not_found / not_completed /
        missing_batches / accepted，路由层据此映射 HTTP 状态码。
        """
        async with self._recalc_admission_lock:
            active = self._active_recalc_id
            if active is not None:
                state = self._recalc_states[active]
                if state.status == "running":
                    return False, {
                        "detail": "已有复算在进行中，请稍后再试",
                        "recalc_id": state.recalc_id,
                        "status": "busy",
                    }, "busy"

            record = self._records.get(sample_id)
            if record is None:
                return False, {"detail": "样本不存在或尚未受理"}, "not_found"
            if record.status != "completed" or record.final_score is None:
                return False, {
                    "detail": "该样本尚未出最终分，不能发起复算",
                    "status": record.status,
                }, "not_completed"

            # 按样本当时选中的两位专家，各自找到包含它的原批
            parts: List[Tuple[int, RetainedBatch]] = []
            missing: List[dict] = []
            for expert_id in record.selected_experts:
                batch_id = record.expert_batch_ids.get(expert_id)
                batch = self._workers[expert_id].get_retained_batch(batch_id)
                if batch is None or sample_id not in batch.sample_ids:
                    missing.append({"expert_id": expert_id, "batch_id": batch_id})
                else:
                    parts.append((expert_id, batch))
            if missing:
                return False, {
                    "detail": "原批记录已被淘汰，无法复算",
                    "missing_batches": missing,
                    "missing_experts": [m["expert_id"] for m in missing],
                }, "missing_batches"

            recalc_id = uuid.uuid4().hex
            state = _RecalcState(
                recalc_id=recalc_id,
                sample_id=sample_id,
                status="running",
                online_final_score=record.final_score,
                normalized_weights=dict(record.normalized_weights),
            )
            self._recalc_states[recalc_id] = state
            self._active_recalc_id = recalc_id
            self._recalc_task = asyncio.create_task(
                self._run_recalc(state, parts), name=f"recalc-{recalc_id}"
            )
            logger.info(
                "recalc %s accepted for sample %s (experts %s, batches %s)",
                recalc_id,
                sample_id,
                [e for e, _ in parts],
                {e: b.batch_id for e, b in parts},
            )
            return True, {
                "recalc_id": recalc_id,
                "sample_id": sample_id,
                "status": "running",
                "selected_experts": list(record.selected_experts),
                "batch_ids": {str(e): b.batch_id for e, b in parts},
            }, "accepted"

    async def _run_recalc(
        self, state: _RecalcState, parts: Sequence[Tuple[int, RetainedBatch]]
    ) -> None:
        """两位专家各自独立开跑；已受理即使用快照跑完，不受后续淘汰影响。"""
        try:
            async def run_one(expert_id: int, batch: RetainedBatch) -> dict:
                worker = self._workers[expert_id]
                # 1) 按当时的输入顺序重跑整个原批
                rerun_scores = await worker.run_recalc(list(batch.vectors))
                target_index = batch.sample_ids.index(state.sample_id)
                # 2) 再单跑这个样本（单独一批），用于对比同批输入的影响
                single_score = float(
                    (await worker.run_recalc([batch.vectors[target_index]]))[0]
                )
                positions = [
                    {
                        "batch_id": batch.batch_id,
                        "batch_index": index,
                        "sample_id": sid,
                        "original_score": float(original),
                        "batch_rerun_score": float(rerun),
                        # 只有目标样本额外做了单跑，其余位置为 null
                        "single_run_score": (
                            single_score if index == target_index else None
                        ),
                        "is_target": index == target_index,
                    }
                    for index, (sid, original, rerun) in enumerate(
                        zip(batch.sample_ids, batch.scores, rerun_scores)
                    )
                ]
                target_row = positions[target_index]
                return {
                    "expert_id": expert_id,
                    "batch_id": batch.batch_id,
                    "batch_size": len(batch.sample_ids),
                    "batch_index": target_index,
                    "sample_id": state.sample_id,
                    "original_score": target_row["original_score"],
                    "batch_rerun_score": target_row["batch_rerun_score"],
                    "single_run_score": single_score,
                    "positions": positions,
                }

            expert_results = await asyncio.gather(
                *(run_one(expert_id, batch) for expert_id, batch in parts)
            )
            weights = state.normalized_weights

            def combine(field_name: str) -> float:
                return float(
                    sum(weights[t["expert_id"]] * t[field_name] for t in expert_results)
                )

            state.results = {
                "expert_results": expert_results,
                "online_final_score": state.online_final_score,
                "batch_rerun_final_score": combine("batch_rerun_score"),
                "single_run_final_score": combine("single_run_score"),
            }
            state.status = "completed"
            logger.info(
                "recalc %s completed for sample %s: online=%.4f batch=%.4f single=%.4f",
                state.recalc_id,
                state.sample_id,
                state.online_final_score or 0.0,
                state.results["batch_rerun_final_score"],
                state.results["single_run_final_score"],
            )
        except asyncio.CancelledError:
            state.status = "cancelled"
            state.detail = "服务停止，复算被取消"
            raise
        except Exception as exc:  # pragma: no cover - 防御性兜底
            logger.exception("recalc %s failed", state.recalc_id)
            state.status = "failed"
            state.detail = f"复算失败: {exc}"

    def get_recalc(self, recalc_id: str) -> Optional[dict]:
        state = self._recalc_states.get(recalc_id)
        return None if state is None else state.as_public()

    def recalc_statuses(self) -> List[dict]:
        return [state.as_public() for state in self._recalc_states.values()]
