"""API 请求/响应模型。"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SubmitRequest(BaseModel):
    vector: List[float] = Field(..., description="工件特征向量，长度需等于 FEATURE_DIM")


class ExpertRouteInfo(BaseModel):
    expert_id: int
    raw_weight: float
    normalized_weight: float


class SubmitAccepted(BaseModel):
    sample_id: str
    status: str
    selected_experts: List[ExpertRouteInfo]
    queue_positions: Dict[str, int]


class SubmitRejected(BaseModel):
    detail: str
    busy_experts: List[int]
    status: str = "rejected"


class ExpertScoreItem(BaseModel):
    expert_id: int
    score: Optional[float] = None
    normalized_weight: float
    done: bool


class SampleStatus(BaseModel):
    sample_id: str
    status: str  # queued / processing / completed / rejected
    selected_experts: List[int]
    expert_scores: List[ExpertScoreItem]
    final_score: Optional[float] = None
    reinspect: Optional[bool] = None
    detail: Optional[str] = None


class ExpertStatus(BaseModel):
    expert_id: int
    paused: bool
    queue_depth: int
    queue_max: int
    batch_size: int
    running_batch: bool
    total_batches: int
    total_samples: int
    retained_batches: int = 0
    retained_batch_ids: List[str] = Field(default_factory=list)


class PauseRequest(BaseModel):
    paused: bool = Field(..., description="true 暂停，false 恢复")


class RetainedBatchInfo(BaseModel):
    batch_id: str
    expert_id: int
    sample_ids: List[str]
    scores: List[float]


# ---------- 缺陷分数复算 ----------


class RecalcRequest(BaseModel):
    sample_id: str = Field(..., description="已出最终分的线上样本号")


class RecalcAccepted(BaseModel):
    recalc_id: str
    sample_id: str
    status: str  # running
    selected_experts: List[int]
    batch_ids: Dict[str, str]


class RecalcRejected(BaseModel):
    detail: str
    status: str = "rejected"
    missing_batches: Optional[List[Dict[str, Optional[str]]]] = None
    missing_experts: Optional[List[int]] = None


class RecalcPosition(BaseModel):
    """原批中的一行：原批号 + 批内样本号 + 原分 + 两次复算分数。"""

    batch_id: str
    batch_index: int
    sample_id: str
    original_score: float
    batch_rerun_score: float
    single_run_score: Optional[float] = None  # 仅目标样本做了单跑
    is_target: bool = False


class RecalcExpertResult(BaseModel):
    """一位专家对其原批的复算结果。"""

    expert_id: int
    batch_id: str
    batch_size: int
    batch_index: int
    sample_id: str
    original_score: float
    batch_rerun_score: float
    single_run_score: float
    positions: List[RecalcPosition]


class RecalcResults(BaseModel):
    expert_results: List[RecalcExpertResult]
    online_final_score: float
    batch_rerun_final_score: float
    single_run_final_score: float


class RecalcStatus(BaseModel):
    recalc_id: str
    sample_id: str
    status: str  # running / completed / failed / cancelled
    online_final_score: Optional[float] = None
    results: Optional[RecalcResults] = None
    detail: Optional[str] = None

