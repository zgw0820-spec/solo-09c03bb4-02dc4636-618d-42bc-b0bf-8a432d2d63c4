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


# ---------- 复算：原批重跑 + 单跑对比 ----------

async def _wait_recalc(orch: Orchestrator, recalc_id: str, timeout: float = 8.0) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        status = orch.get_recalc(recalc_id)
        if status and status["status"] in ("completed", "failed", "cancelled"):
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"复算 {recalc_id} 未在 {timeout}s 内结束")


async def _case_recalc_reruns_original_batch() -> None:
    orch = Orchestrator(
        batch_size=3,
        queue_max=32,
        linger_seconds=0.0,
        inference_delay_seconds=0.0,
        retain_batches=4,
    )
    await orch.start()
    try:
        rng = np.random.default_rng(21)
        # 灌入 6 条，确保目标样本所在批次里还有其他样本
        ids = []
        for _ in range(6):
            ok, payload = await orch.submit(rng.normal(size=DIM))
            assert ok
            ids.append(payload["sample_id"])
        statuses = [await _wait_completed(orch, sid) for sid in ids]
        target = statuses[0]

        before_stats = [w.stats() for w in orch.workers]
        ok, payload, reason = await orch.submit_recalc(target["sample_id"])
        assert ok and reason == "accepted", payload
        result = await _wait_recalc(orch, payload["recalc_id"])
        assert result["status"] == "completed", result

        results = result["results"]
        assert result["online_final_score"] == target["final_score"]
        assert results["online_final_score"] == target["final_score"]
        # 两位专家各自给出了原批复算结果
        assert {r["expert_id"] for r in results["expert_results"]} == set(
            target["selected_experts"]
        )
        assert len(results["expert_results"]) == 2
        for expert_result in results["expert_results"]:
            assert expert_result["batch_size"] <= 3
            assert 0 <= expert_result["batch_index"] < expert_result["batch_size"]
            positions = expert_result["positions"]
            assert len(positions) == expert_result["batch_size"]
            assert [p["batch_index"] for p in positions] == list(range(len(positions)))
            assert all(p["batch_id"] == expert_result["batch_id"] for p in positions)
            assert sum(1 for p in positions if p["is_target"]) == 1
            # 固定权重下，按原批顺序重跑与单跑都应复现原分
            assert abs(expert_result["batch_rerun_score"] - expert_result["original_score"]) < 1e-12
            assert abs(expert_result["single_run_score"] - expert_result["original_score"]) < 1e-12
            for p in positions:
                assert abs(p["batch_rerun_score"] - p["original_score"]) < 1e-12
                if p["is_target"]:
                    assert p["single_run_score"] is not None
                else:
                    assert p["single_run_score"] is None
        assert abs(results["batch_rerun_final_score"] - target["final_score"]) < 1e-12
        assert abs(results["single_run_final_score"] - target["final_score"]) < 1e-12

        # 复算只允许一轮；结束后可再次受理
        ok2, payload2, reason2 = await orch.submit_recalc(target["sample_id"])
        assert ok2 and reason2 == "accepted"

        # 复算不改变线上批次计数与留存
        after_stats = [w.stats() for w in orch.workers]
        for before, after in zip(before_stats, after_stats):
            assert after["total_batches"] == before["total_batches"]
            assert after["total_samples"] == before["total_samples"]
            assert after["retained_batches"] == before["retained_batches"]
    finally:
        await orch.stop()


async def _case_recalc_rejects_missing_batch() -> None:
    # 只留 1 个批次：目标批次很快被后续批次挤掉
    orch = Orchestrator(
        batch_size=2,
        queue_max=64,
        linger_seconds=0.0,
        inference_delay_seconds=0.0,
        retain_batches=1,
    )
    await orch.start()
    try:
        rng = np.random.default_rng(33)
        ok, payload = await orch.submit(rng.normal(size=DIM))
        assert ok
        target_id = payload["sample_id"]
        await _wait_completed(orch, target_id)
        target = orch.get_status(target_id)
        batch_ids = {
            e: orch._records[target_id].expert_batch_ids[e]
            for e in target["selected_experts"]
        }

        # 再跑足够多的样本，把原批全部挤出留存（每专家只留最近 1 批）
        for _ in range(24):
            ok2, _ = await orch.submit(rng.normal(size=DIM))
            if ok2:
                pass
        # 等待线上清空
        deadline = asyncio.get_running_loop().time() + 3.0
        while any(w.queue_depth or w.running_batch for w in orch.workers):
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)
        for e, batch_id in batch_ids.items():
            assert orch.worker(e).get_retained_batch(batch_id) is None

        ok3, rejected, reason = await orch.submit_recalc(target_id)
        assert not ok3 and reason == "missing_batches", rejected
        missing = {m["expert_id"]: m["batch_id"] for m in rejected["missing_batches"]}
        assert missing == batch_ids, "必须指出缺的是哪个专家的哪一批"
    finally:
        await orch.stop()


async def _case_recalc_runs_after_eviction_once_accepted() -> None:
    orch = Orchestrator(
        batch_size=2,
        queue_max=16,
        linger_seconds=0.0,
        inference_delay_seconds=0.05,
        retain_batches=2,
    )
    await orch.start()
    try:
        rng = np.random.default_rng(44)
        ok, payload = await orch.submit(rng.normal(size=DIM))
        assert ok
        target_id = payload["sample_id"]
        await _wait_completed(orch, target_id)

        ok2, accepted, reason = await orch.submit_recalc(target_id)
        assert ok2 and reason == "accepted"
        # 复算刚受理就把所有留存清空，模拟原批被淘汰
        for w in orch.workers:
            w._retained.clear()
        result = await _wait_recalc(orch, accepted["recalc_id"])
        assert result["status"] == "completed", result
        assert result["results"]["expert_results"]
    finally:
        await orch.stop()


async def _case_recalc_single_flight() -> None:
    orch = Orchestrator(
        batch_size=2,
        queue_max=16,
        linger_seconds=0.0,
        inference_delay_seconds=0.1,
        retain_batches=4,
    )
    await orch.start()
    try:
        rng = np.random.default_rng(55)
        ok, payload = await orch.submit(rng.normal(size=DIM))
        assert ok
        target_id = payload["sample_id"]
        await _wait_completed(orch, target_id)

        ok2, accepted, reason = await orch.submit_recalc(target_id)
        assert ok2 and reason == "accepted"
        # 一轮未结束时再次发起 -> 忙
        ok3, busy, reason3 = await orch.submit_recalc(target_id)
        assert not ok3 and reason3 == "busy"
        assert busy["status"] == "busy"
        await _wait_recalc(orch, accepted["recalc_id"])

        # 结束（即使已完成）后可再次受理
        ok4, _, reason4 = await orch.submit_recalc(target_id)
        assert ok4 and reason4 == "accepted"
    finally:
        await orch.stop()


async def _case_recalc_respects_pause_and_online_first() -> None:
    orch = Orchestrator(
        batch_size=2,
        queue_max=16,
        linger_seconds=0.0,
        inference_delay_seconds=0.0,
        retain_batches=8,
    )
    await orch.start()
    experts = [w.expert_id for w in orch.workers]
    # 暂停全部专家，先让线上样本堆积
    for e in experts:
        orch.set_paused(e, True)
    try:
        rng = np.random.default_rng(66)
        ok, payload = await orch.submit(rng.normal(size=DIM))
        assert ok
        target_id = payload["sample_id"]

        ok2, accepted, reason = await orch.submit_recalc(target_id)
        assert not ok2 and reason == "not_completed"

        # 目标先出分，再暂停并堆积线上样本
        for e in experts:
            orch.set_paused(e, False)
        await _wait_completed(orch, target_id)

        for e in experts:
            orch.set_paused(e, True)
        pending_ids = []
        for _ in range(6):
            ok3, p = await orch.submit(rng.normal(size=DIM))
            if ok3:
                pending_ids.append(p["sample_id"])

        ok4, accepted, reason4 = await orch.submit_recalc(target_id)
        assert ok4 and reason4 == "accepted"
        await asyncio.sleep(0.2)
        # 线上样本尚未处理完，复算不能完成（暂停 + 先处理线上）
        assert orch.get_recalc(accepted["recalc_id"])["status"] == "running"
        assert any(orch.get_status(sid)["status"] != "completed" for sid in pending_ids)

        for e in experts:
            orch.set_paused(e, False)
        result = await _wait_recalc(orch, accepted["recalc_id"])
        assert result["status"] == "completed"
        # 复算完成时，等候中的线上样本都已出分
        for sid in pending_ids:
            assert orch.get_status(sid)["status"] == "completed"
    finally:
        for e in experts:
            orch.set_paused(e, False)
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

            # 复算：正常受理并逐位返回两位专家原批信息
            r = await client.post("/recalcs", json={"sample_id": sid})
            assert r.status_code == 202, r.text
            accepted = r.json()
            assert accepted["status"] == "running"
            assert set(accepted["batch_ids"]) == {str(e) for e in final["selected_experts"]}

            recalc = None
            for _ in range(200):
                r = await client.get(f"/recalcs/{accepted['recalc_id']}")
                assert r.status_code == 200
                if r.json()["status"] == "completed":
                    recalc = r.json()
                    break
                await asyncio.sleep(0.02)
            assert recalc is not None
            assert abs(recalc["results"]["online_final_score"] - final["final_score"]) < 1e-12
            assert len(recalc["results"]["expert_results"]) == 2

            # 复算列表
            r = await client.get("/recalcs")
            assert r.status_code == 200 and len(r.json()) >= 1

            # 未出分的样本号 -> 404；不存在的复算号 -> 404
            r = await client.post("/recalcs", json={"sample_id": "nope"})
            assert r.status_code == 404
            r = await client.get("/recalcs/nope")
            assert r.status_code == 404

            # 专家状态里能看到留存批次（至少被本样本选中的两位专家有留存）
            r = await client.get("/experts")
            stats = r.json()
            assert all("retained_batches" in e for e in stats)
            retained = {e["expert_id"]: e["retained_batches"] for e in stats}
            assert all(retained[e] >= 1 for e in final["selected_experts"])

            # 留存批次可查：原批按当时输入顺序列出样本号与分数
            for expert_id in final["selected_experts"]:
                r = await client.get(f"/experts/{expert_id}/batches")
                assert r.status_code == 200
                batches = r.json()
                assert batches and all(b["expert_id"] == expert_id for b in batches)
                target_batch = next(
                    b for b in batches if b["batch_id"] == accepted["batch_ids"][str(expert_id)]
                )
                assert sid in target_batch["sample_ids"]
                assert len(target_batch["sample_ids"]) == len(target_batch["scores"])
            r = await client.get("/experts/9/batches")
            assert r.status_code == 404


# ---------- 驱动：一个事件循环顺序执行全部 async 用例 ----------

async def _run_async_cases() -> None:
    await _case_submit_and_score()
    await _case_reject_when_either_queue_full()
    await _case_paused_expert_does_not_block_others()
    await _case_batching_limits()
    await _case_recalc_reruns_original_batch()
    await _case_recalc_rejects_missing_batch()
    await _case_recalc_runs_after_eviction_once_accepted()
    await _case_recalc_single_flight()
    await _case_recalc_respects_pause_and_online_first()
    await _case_http_api()


def test_async_suite() -> None:
    asyncio.run(_run_async_cases())
