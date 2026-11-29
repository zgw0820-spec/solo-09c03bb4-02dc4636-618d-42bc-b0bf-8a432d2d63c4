"""固定门控与三个缺陷分类专家，全部基于 NumPy，权重在启动时固定。

- FixedGate：对工件特征做线性变换 + softmax，产出 3 个专家的固定权重。
  分数最高的两个专家被选中，权重按两者之和重新归一化后用于分数合成。
- DefectExpert：3 个结构相同、参数不同的小型 MLP（tanh 隐层 + sigmoid 输出），
  输出 0~1 的缺陷分数。权重用固定随机种子生成，进程内/容器重启后保持确定。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .config import settings


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class FixedGate:
    """固定门控：softmax(W·x + b) 得到专家权重。"""

    def __init__(self, feature_dim: int, expert_count: int, seed: int = 20261129) -> None:
        rng = np.random.default_rng(seed)
        # 固定权重：门控不随请求更新
        self._w = rng.normal(0.0, 1.0 / np.sqrt(feature_dim), size=(expert_count, feature_dim))
        self._b = rng.normal(0.0, 0.1, size=expert_count)
        self.expert_count = expert_count

    def weights(self, x: np.ndarray) -> np.ndarray:
        """单条向量 -> 长度 expert_count 的 softmax 权重。"""
        logits = self._w @ x + self._b
        logits = logits - logits.max()
        exp = np.exp(logits)
        return exp / exp.sum()

    @staticmethod
    def select_top2(weights: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """挑选权重最高的两个专家，并按两项之和重新归一化。

        返回 (专家编号列表[权重降序], 归一化后的两项权重)。
        """
        top2_idx = np.argsort(weights)[-2:][::-1].tolist()
        top2 = weights[top2_idx]
        normalized = top2 / top2.sum()
        return top2_idx, normalized


class DefectExpert:
    """单个缺陷分类专家：MLP(tanh) -> sigmoid，输出缺陷分数。"""

    def __init__(self, expert_id: int, feature_dim: int, hidden: int) -> None:
        self.expert_id = expert_id
        # 每个专家独立种子，参数互不相同但固定可复现
        rng = np.random.default_rng(73001 + expert_id * 997)
        self._w1 = rng.normal(0.0, 1.0 / np.sqrt(feature_dim), size=(hidden, feature_dim))
        self._b1 = rng.normal(0.0, 0.1, size=hidden)
        self._w2 = rng.normal(0.0, 1.0 / np.sqrt(hidden), size=hidden)
        self._b2 = float(rng.normal(0.0, 0.1))

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """对 (N, feature_dim) 的批次一次性推理，返回长度 N 的缺陷分数。"""
        hidden = np.tanh(batch @ self._w1.T + self._b1)
        logits = hidden @ self._w2 + self._b2
        return _sigmoid(logits)


@dataclass(frozen=True)
class GateDecision:
    """门控对一条向量的裁决。"""

    selected_experts: Tuple[int, int]
    raw_weights: Tuple[float, float]
    normalized_weights: Tuple[float, float]


class ExpertPool:
    """持有门控与全部专家，供编排器调用。"""

    def __init__(self) -> None:
        dim = settings.feature_dim
        n = settings.expert_count
        self.gate = FixedGate(dim, n)
        self.experts: List[DefectExpert] = [
            DefectExpert(i, dim, settings.expert_hidden) for i in range(n)
        ]

    @property
    def expert_count(self) -> int:
        return len(self.experts)

    def route(self, vector: np.ndarray) -> GateDecision:
        weights = self.gate.weights(vector)
        idx, normalized = FixedGate.select_top2(weights)
        return GateDecision(
            selected_experts=(idx[0], idx[1]),
            raw_weights=(float(weights[idx[0]]), float(weights[idx[1]])),
            normalized_weights=(float(normalized[0]), float(normalized[1])),
        )

    def infer(self, expert_id: int, vectors: Sequence[np.ndarray]) -> np.ndarray:
        """指定专家对一组向量做批推理。"""
        batch = np.asarray(np.vstack(vectors), dtype=np.float64)
        return self.experts[expert_id].predict_batch(batch)
