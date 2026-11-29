"""关键流程自测。

不依赖 pytest-asyncio：统一在一个事件循环里跑 async 测试，
通过 httpx.ASGITransport 直接驱动 FastAPI（无需监听端口）。
"""

from __future__ import annotations

import asyncio
import os

# 用小容量、可控延迟的配置跑测试（必须在导入 app 配置前设置）
os.environ.setdefault("FEATURE_DIM", "16")
os.environ.setdefault("EXPERT_QUEUE_MAX", "4")
os.environ.setdefault("EXPERT_BATCH_SIZE", "3")
os.environ.setdefault("BATCH_LINGER_MS", "10")
os.environ.setdefault("INFERENCE_DELAY_MS", "0")

import httpx  # noqa: E402
import numpy as np  # noqa: E402

from app.batching import Orchestrator  # noqa: E402
from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from app.models import ExpertPool, FixedGate  # noqa: E402

DIM = settings.feature_dim


def _vec(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, size=DIM)


async def _wait_completed(orch: Orchestrator, sample_id: str, timeout: float = 5.0) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        status = orch.get_status(sample_id)
        if status and status["status"] == "completed":
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"sample {sample_id} 未在 {timeout}s 内完成")


# ---------- 模型层 ----------

def test_gate_and_experts_are_deterministic() -> None:
    pool1, pool2 = ExpertPool(), ExpertPool()
    x = _vec(1)
    d1, d2 = pool1.route(x), pool2.route(x)
    assert d1.selected_experts == d2.selected_experts
    assert np.allclose(d1.normalized_weights, d2.normalized_weights)
    # 归一化权重之和为 1，且恰好选两个专家
    assert len(d1.selected_experts) == 2
    assert abs(sum(d1.normalized_weights) - 1.0) < 1e-12

    w = pool1.gate.weights(x)
    idx, norm = FixedGate.select_top2(w)
    # 选中的就是权重最高的两位，且按降序排列
    assert w[idx[0]] >= w[idx[1]]
    assert w[idx[1]] >= np.delete(w, idx).max()

    # 专家输出在 [0,1]，且批推理与单条推理结果一致
    batch = np.vstack([_vec(2), _vec(3)])
    scores = pool1.experts[0].predict_batch(batch)
    assert scores.shape == (2,)
    assert ((0.0 <= scores) & (scores <= 1.0)).all()
    single = pool1.experts[0].predict_batch(batch[:1])
    assert np.isclose(scores[0], single[0])


# ---------- 编排器：正常出分 ----------

async def _case_submit_and_score() -> None:
    orch = Orchestrator(inference_delay_seconds=0.0)
    await orch.start()
    try:
        x = _vec(10)
        decision = orch.pool.route(x)
        accepted, payload = await orch.submit(x)
        assert accepted
        sid = payload["sample_id"]
        assert payload["selected_experts"][0]["expert_id"] in decision.selected_experts
        assert set(payload["queue_positions"]) == {str(e) for e in decision.selected_experts}

        status = await _wait_completed(orch, sid)
        # 两个专家都出分
        assert all(item["done"] for item in status["expert_scores"])
        # 最终分 = 归一化权重的加权和
        expect = sum(
            item["normalized_weight"] * item["score"] for item in status["expert_scores"]
        )
        assert abs(status["final_score"] - expect) < 1e-12
        assert 0.0 <= status["final_score"] <= 1.0
        assert status["reinspect"] == (status["final_score"] >= settings.reinspect_threshold)
    finally:
        await orch.stop()


# ---------- 队列受理：两边都有空位才入队，忙则两边都不入 ----------

async def _case_reject_when_either_queue_full() -> None:
    # 队列容量 2，暂停全部专家，让入队的样本一直堆积
    orch = Orchestrator(queue_max=2, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    for w in orch.workers:
        w.set_paused(True)
    try:
        # 持续提交直到出现拒收（暂停状态下队列只增不减）
        accepted_ids = []
        rejected = None
        rng = np.random.default_rng(99)
        for i in range(60):
            v = rng.normal(size=DIM)
            ok, payload = await orch.submit(v)
            if ok:
                accepted_ids.append(payload["sample_id"])
            else:
                rejected = payload
                break
        assert rejected is not None, "小队列下应当出现忙拒收"
        assert rejected["busy_experts"], "拒收原因必须指出忙的专家"

        # 关键规则：被拒收的样本在任何专家队列里都不存在
        total_queued = sum(w.queue_depth for w in orch.workers)
        assert total_queued == 2 * len(accepted_ids), "拒收样本不得残留在任一队列"

        # 恢复后全部已受理样本都能出分
        for w in orch.workers:
            w.set_paused(False)
        for sid in accepted_ids:
            status = await _wait_completed(orch, sid)
            assert status["status"] == "completed"
    finally:
        await orch.stop()


# ---------- 暂停隔离：不依赖暂停专家的样本照常出分 ----------

async def _case_paused_expert_does_not_block_others() -> None:
    orch = Orchestrator(queue_max=8, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    try:
        # 暂停专家 0，只寻找路由不含 0 的样本（只依赖 1、2）
        orch.set_paused(0, True)
        independent_id = None
        rng = np.random.default_rng(7)
        for _ in range(200):
            v = rng.normal(size=DIM)
            decision = orch.pool.route(v)
            if 0 not in decision.selected_experts:
                ok, payload = await orch.submit(v)
                assert ok
                independent_id = payload["sample_id"]
                break
        assert independent_id is not None, "应能找到不经过专家 0 的样本"

        status = await _wait_completed(orch, independent_id, timeout=3.0)
        assert status["status"] == "completed"
        assert set(status["selected_experts"]) == {1, 2}

        # 而经过专家 0 的样本会一直停留在未完成状态
        dependent_vec = None
        for _ in range(200):
            v = rng.normal(size=DIM)
            if 0 in orch.pool.route(v).selected_experts:
                dependent_vec = v
                break
        assert dependent_vec is not None
        ok, payload = await orch.submit(dependent_vec)
        assert ok
        dep_id = payload["sample_id"]
        await asyncio.sleep(0.15)
        dep_status = orch.get_status(dep_id)
        assert dep_status["status"] != "completed"

        # 恢复专家 0 后，依赖它的样本也能完成
        orch.set_paused(0, False)
        dep_status = await _wait_completed(orch, dep_id)
        assert dep_status["status"] == "completed"
    finally:
        await orch.stop()


# ---------- 批次上限：每批不超过 batch_size，同一时刻只跑一批 ----------

async def _case_batching_limits() -> None:
    batch_size = 3
    orch = Orchestrator(
        batch_size=batch_size,
        queue_max=64,
        linger_seconds=0.0,
        inference_delay_seconds=0.05,
    )
    await orch.start()
    # 暂停后一次性灌入 10 条，再恢复，观察批次切分
    for w in orch.workers:
        w.set_paused(True)
    try:
        rng = np.random.default_rng(3)
        ids = []
        for _ in range(10):
            ok, payload = await orch.submit(rng.normal(size=DIM))
            assert ok
            ids.append(payload["sample_id"])
    finally:
        for w in orch.workers:
            w.set_paused(False)
    try:
        for sid in ids:
            await _wait_completed(orch, sid)
        # 每个专家累计处理的样本数 = 批次数*batch_size 的余数约束
        for w in orch.workers:
            stats = w.stats()
            handled = stats["total_samples"]
            batches = stats["total_batches"]
            assert batches >= 1
            # 除最后一批外，每批都应装满
            assert handled <= batches * batch_size
            assert handled > (batches - 1) * batch_size
            assert not stats["running_batch"]
    finally:
        await orch.stop()


# ---------- HTTP API 全流程 ----------

async def _case_http_api() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 生命周期手动管理
        async with app.router.lifespan_context(app):
            r = await client.get("/health")
            assert r.status_code == 200

            r = await client.get("/experts")
            assert r.status_code == 200 and len(r.json()) == 3

            # 维度错误
            r = await client.post("/samples", json={"vector": [0.1, 0.2]})
            assert r.status_code == 422

            # 正常提交
            vec = list(_vec(5))
            r = await client.post("/samples", json={"vector": vec})
            assert r.status_code == 202
            sid = r.json()["sample_id"]

            # 轮询查分
            final = None
            for _ in range(100):
                r = await client.get(f"/samples/{sid}")
                assert r.status_code == 200
                body = r.json()
                if body["status"] == "completed":
                    final = body
                    break
                await asyncio.sleep(0.02)
            assert final is not None and final["final_score"] is not None

            # 不存在的样本号
            r = await client.get("/samples/nope")
            assert r.status_code == 404

            # 暂停 / 恢复专家
            r = await client.post("/experts/1/pause", json={"paused": True})
            assert r.status_code == 200 and r.json()["paused"] is True
            r = await client.post("/experts/1/pause", json={"paused": False})
            assert r.status_code == 200 and r.json()["paused"] is False

            # 非法专家号
            r = await client.post("/experts/9/pause", json={"paused": True})
            assert r.status_code == 404


# ---------- 驱动：一个事件循环顺序执行全部 async 用例 ----------

async def _run_async_cases() -> None:
    await _case_submit_and_score()
    await _case_reject_when_either_queue_full()
    await _case_paused_expert_does_not_block_others()
    await _case_batching_limits()
    await _case_http_api()


def test_async_suite() -> None:
    asyncio.run(_run_async_cases())
