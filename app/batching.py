"""组批推理编排。

每个专家对应一个 ExpertWorker：
- 拥有独立的有界等候队列（容量 queue_max）；
- 单消费者任务，同一时刻该专家只推理一个批次（asyncio.Lock 再兜底）；
- 可暂停/恢复：暂停期间不再启动新批次，已入队样本保留；
- 各专家互不阻塞，某个专家暂停不影响其他专家出分。

Orchestrator 负责门控路由与受理规则：
- 每条向量交给门控权重最高的两个专家；
- 两个目标队列都有空位才受理，样本在两边同时入队；
- 任一队列满则整体拒绝（两边都不入队），返回忙；
- 两个专家都出分后按归一化权重合成最终缺陷分数。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import settings
from .models import ExpertPool, GateDecision

logger = logging.getLogger("qc_scheduler")

ScoreCallback = Callable[[str, int, float], Awaitable[None]]


@dataclass
class QueueItem:
    sample_id: str
    vector: np.ndarray


@dataclass
class _SampleRecord:
    sample_id: str
    vector: np.ndarray
    selected_experts: List[int]
    normalized_weights: Dict[int, float]
    raw_weights: Dict[int, float]
    scores: Dict[int, float] = field(default_factory=dict)
    status: str = "queued"
    detail: Optional[str] = None
    final_score: Optional[float] = None
    reinspect: Optional[bool] = None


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
    ) -> None:
        self.expert_id = expert_id
        self._pool = pool
        self._executor = executor
        self._on_score = on_score
        self._batch_size = batch_size
        self._inference_delay = inference_delay_seconds
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue(maxsize=queue_max)
        self._infer_lock = asyncio.Lock()
        # 运行信号：set=运行中，clear=已暂停
        self._running = asyncio.Event()
        self._running.set()
        self._task: Optional[asyncio.Task[None]] = None
        self._linger = linger_seconds
        self._running_batch = False
        self._total_batches = 0
        self._total_samples = 0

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
        return self._running_batch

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
            "running_batch": self._running_batch,
            "total_batches": self._total_batches,
            "total_samples": self._total_samples,
        }

    async def _consume(self) -> None:
        while True:
            # 1) 阻塞等待第一条样本
            first = await self._queue.get()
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
                self._running_batch = True
                async with self._infer_lock:
                    if self._inference_delay > 0:
                        # 模拟模型推理耗时，便于在测试中观察排队与忙状态
                        await asyncio.sleep(self._inference_delay)
                    vectors = [it.vector for it in items]
                    scores = await asyncio.get_running_loop().run_in_executor(
                        self._executor, self._pool.infer, self.expert_id, vectors
                    )
                self._total_batches += 1
                self._total_samples += len(items)
                # 5) 逐条回调上报分数
                for item, score in zip(items, scores):
                    await self._on_score(item.sample_id, self.expert_id, float(score))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("expert %s batch failed", self.expert_id)
            finally:
                self._running_batch = False
                for _ in items:
                    self._queue.task_done()


class Orchestrator:
    """门控路由 + 双队列受理 + 分数合成。"""

    def __init__(
        self,
        batch_size: Optional[int] = None,
        queue_max: Optional[int] = None,
        linger_seconds: Optional[float] = None,
        inference_delay_seconds: Optional[float] = None,
    ) -> None:
        self._pool = ExpertPool()
        # 每个专家最多一个批次在跑，线程池容量与专家数相同
        self._executor = ThreadPoolExecutor(
            max_workers=self._pool.expert_count, thread_name_prefix="expert-infer"
        )
        self._records: Dict[str, _SampleRecord] = {}
        # 受理锁：保证“检查两个队列空位 + 双边入队”是原子操作
        self._admission_lock = asyncio.Lock()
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
            "orchestrator started: %s experts, batch_size=%s, queue_max=%s",
            len(self._workers),
            settings.batch_size,
            settings.queue_max,
        )

    async def stop(self) -> None:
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

    async def _on_score(self, sample_id: str, expert_id: int, score: float) -> None:
        record = self._records.get(sample_id)
        if record is None:  # 理论上不会发生
            return
        record.scores[expert_id] = score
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
