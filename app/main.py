"""FastAPI 入口：提交向量、暂停/恢复专家、按号查分。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .batching import Orchestrator
from .config import settings
from .schemas import (
    ExpertStatus,
    PauseRequest,
    RecalcAccepted,
    RecalcRejected,
    RecalcRequest,
    RecalcStatus,
    RetainedBatchInfo,
    SampleStatus,
    SubmitAccepted,
    SubmitRejected,
    SubmitRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("qc_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    orchestrator = Orchestrator()
    await orchestrator.start()
    app.state.orchestrator = orchestrator
    try:
        yield
    finally:
        await orchestrator.stop()


app = FastAPI(
    title="质检线缺陷评分服务",
    description=(
        "门控把每条工件向量路由给权重最高的两个缺陷分类专家，"
        "各专家独立组批推理，按归一化权重合成最终缺陷分数。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _orchestrator(app: FastAPI) -> Orchestrator:
    return app.state.orchestrator


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "expert_count": settings.expert_count}


@app.post("/samples", status_code=202, responses={503: {"model": SubmitRejected}})
async def submit_sample(req: SubmitRequest):
    if len(req.vector) != settings.feature_dim:
        raise HTTPException(
            status_code=422,
            detail=f"特征维度应为 {settings.feature_dim}，实际收到 {len(req.vector)}",
        )
    import numpy as np

    vector = np.asarray(req.vector, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise HTTPException(status_code=422, detail="特征向量包含 NaN 或无穷值")

    accepted, payload = await _orchestrator(app).submit(vector)
    if not accepted:
        # 两边队列都没有空位（或其中之一满），整体拒收
        raise HTTPException(status_code=503, detail=payload)
    return payload


@app.get("/samples/{sample_id}", response_model=SampleStatus)
async def get_sample(sample_id: str) -> dict:
    status = _orchestrator(app).get_status(sample_id)
    if status is None:
        raise HTTPException(status_code=404, detail="样本不存在或尚未受理")
    return status


@app.get("/experts", response_model=list[ExpertStatus])
async def list_experts() -> list:
    return _orchestrator(app).expert_statuses()


@app.get("/experts/{expert_id}/batches", response_model=list[RetainedBatchInfo])
async def list_expert_batches(expert_id: int) -> list:
    orchestrator = _orchestrator(app)
    if not 0 <= expert_id < settings.expert_count:
        raise HTTPException(
            status_code=404,
            detail=f"专家编号应在 0..{settings.expert_count - 1} 之间",
        )
    return orchestrator.expert_batches(expert_id)


@app.post("/experts/{expert_id}/pause", response_model=ExpertStatus)
async def set_expert_pause(expert_id: int, req: PauseRequest) -> dict:
    orchestrator = _orchestrator(app)
    if not 0 <= expert_id < settings.expert_count:
        raise HTTPException(
            status_code=404,
            detail=f"专家编号应在 0..{settings.expert_count - 1} 之间",
        )
    orchestrator.set_paused(expert_id, req.paused)
    return orchestrator.worker(expert_id).stats()


@app.post(
    "/recalcs",
    status_code=202,
    response_model=RecalcAccepted,
    responses={404: {"model": RecalcRejected}, 409: {"model": RecalcRejected},
               422: {"model": RecalcRejected}, 503: {"model": RecalcRejected}},
)
async def submit_recalc(req: RecalcRequest):
    accepted, payload, reason = await _orchestrator(app).submit_recalc(req.sample_id)
    if accepted:
        return payload
    if reason == "busy":
        raise HTTPException(status_code=503, detail=payload)
    if reason == "not_found":
        raise HTTPException(status_code=404, detail=payload)
    if reason == "not_completed":
        raise HTTPException(status_code=409, detail=payload)
    if reason == "missing_batches":
        raise HTTPException(status_code=422, detail=payload)
    raise HTTPException(status_code=500, detail="未知的复算受理结果")


@app.get("/recalcs", response_model=list[RecalcStatus])
async def list_recalcs() -> list:
    return _orchestrator(app).recalc_statuses()


@app.get("/recalcs/{recalc_id}", response_model=RecalcStatus)
async def get_recalc(recalc_id: str) -> dict:
    status = _orchestrator(app).get_recalc(recalc_id)
    if status is None:
        raise HTTPException(status_code=404, detail="复算任务不存在")
    return status
