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


class PauseRequest(BaseModel):
    paused: bool = Field(..., description="true 暂停，false 恢复")
