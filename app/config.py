"""运行参数，全部可通过环境变量覆盖，方便容器化部署。"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    feature_dim: int = _get_int("FEATURE_DIM", 16)
    expert_count: int = _get_int("EXPERT_COUNT", 3)
    expert_hidden: int = _get_int("EXPERT_HIDDEN", 8)
    # 每个专家每批最多推理多少条
    batch_size: int = _get_int("EXPERT_BATCH_SIZE", 8)
    # 每个专家等候队列的最大长度
    queue_max: int = _get_int("EXPERT_QUEUE_MAX", 32)
    # 组批时为凑批额外等待的时间（毫秒）
    batch_linger_ms: int = _get_int("BATCH_LINGER_MS", 20)
    # 模拟模型推理耗时（毫秒），实际 numpy 计算之外的占位延迟
    inference_delay_ms: int = _get_int("INFERENCE_DELAY_MS", 50)
    # 复检门限：最终缺陷分数达到该值即建议复检
    reinspect_threshold: float = _get_float("REINSPECT_THRESHOLD", 0.5)
    # 每个专家最多留存多少个成功的线上批次，供复算查询原批
    online_batch_retention: int = _get_int("ONLINE_BATCH_RETENTION", 16)


settings = Settings()
