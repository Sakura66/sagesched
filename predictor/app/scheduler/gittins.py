"""
Gittins Index 计算与调度策略。

基于 SageSched 论文：对于成本分布 D，Gittins Index 定义为：
G(D) = inf[Δ>0] E[min{X,Δ}] / P(X≤Δ)

其中 X ~ D。Gittins Index 越低，调度优先级越高。
这是最小化平均完成时间（TTLT）的最优策略。

实现细节：
- 使用成本分布（而非点估计）计算 Gittins Index
- 将成本范围分成多个 bucket，只在跨越边界时更新 index
- 支持增量式索引刷新，减少计算开销
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class GittinsConfig:
    """Gittins Index 调度配置。"""

    # 成本 bucket 数量（论文默认 10）
    num_cost_buckets: int = 10

    # 计算 Gittins Index 时的 Δ 搜索精度
    delta_search_steps: int = 50

    # 成本分布最小样本数（少于此数则用保守估计）
    min_samples_for_distribution: int = 3

    # 默认 Gittins Index（无分布时使用）
    default_gittins_index: float = 1.0

    # 启发式 fallback 的惩罚系数
    heuristic_penalty: float = 1.5

    # 低置信度的惩罚系数
    low_confidence_penalty: float = 1.2

    # 低置信度阈值
    low_confidence_threshold: float = 0.35


DEFAULT_GITTINS_CONFIG = GittinsConfig()


def compute_gittins_index_from_samples(
    cost_samples: List[float],
    *,
    config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
) -> float:
    """
    从成本样本计算 Gittins Index。

    Gittins Index 公式: G(D) = inf[Δ>0] E[min{X,Δ}] / P(X≤Δ)

    较低的 Gittins Index 意味着更高的调度优先级。

    Args:
        cost_samples: 成本样本列表
        config: Gittins 配置

    Returns:
        Gittins Index 值
    """
    if not cost_samples or len(cost_samples) < config.min_samples_for_distribution:
        return config.default_gittins_index

    arr = np.array(cost_samples, dtype=np.float64)
    n = len(arr)

    # 计算样本范围
    min_cost = float(np.min(arr))
    max_cost = float(np.max(arr))

    if max_cost <= min_cost or max_cost <= 0:
        return config.default_gittins_index

    # 在 (0, max_cost] 范围内搜索最优 Δ
    best_gittins = float('inf')

    for i in range(1, config.delta_search_steps + 1):
        delta = (i / config.delta_search_steps) * max_cost
        if delta <= 0:
            continue

        # E[min{X, Δ}]
        clipped = np.minimum(arr, delta)
        expected_min = float(np.mean(clipped))

        # P(X ≤ Δ)
        prob_le_delta = float(np.mean(arr <= delta))

        if prob_le_delta <= 0:
            continue

        gittins = expected_min / prob_le_delta
        best_gittins = min(best_gittins, gittins)

    if math.isinf(best_gittins):
        return config.default_gittins_index

    return float(best_gittins)


def compute_gittins_index_from_distribution(
    mean: float,
    std: float,
    p50: float,
    p90: float,
    p95: float,
    *,
    config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
) -> float:
    """
    从分布统计量近似计算 Gittins Index。

    当没有原始样本时，使用分位数信息重构近似分布。

    Args:
        mean, std, p50, p90, p95: 分布统计量
        config: Gittins 配置

    Returns:
        近似的 Gittins Index
    """
    if mean <= 0 or p50 <= 0:
        return config.default_gittins_index

    # 使用分位数重构近似样本
    # 假设分布可以由几个关键点近似
    synthetic_samples = [
        max(0.1, mean - 2 * std),  # ~5th percentile
        max(0.1, mean - std),       # ~16th percentile
        p50,                         # 50th percentile
        mean,                        # mean
        p90,                         # 90th percentile
        p95,                         # 95th percentile
        p95 + (p95 - p90),          # ~99th percentile
    ]

    # 根据分位数给不同的权重
    weights = [0.05, 0.11, 0.34, 0.0, 0.40, 0.05, 0.05]  # 近似正态分布权重

    # 加权采样
    expanded_samples = []
    for sample, weight in zip(synthetic_samples, weights):
        count = max(1, int(weight * 100))
        expanded_samples.extend([sample] * count)

    return compute_gittins_index_from_samples(expanded_samples, config=config)


@dataclass
class CostBucket:
    """成本 bucket，用于增量式 Gittins Index 刷新。"""

    bucket_id: int
    low: float
    high: float
    gittins_index: float = 1.0
    sample_count: int = 0
    last_updated_count: int = 0

    def contains(self, cost: float) -> bool:
        return self.low <= cost < self.high


@dataclass
class GittinsIndexCache:
    """
    Gittins Index 缓存，支持动态 bucket 刷新。

    根据论文：将成本范围分成 N 个 bucket，只在成本跨越 bucket 边界时
    更新 Gittins Index，平衡计算开销和调度及时性。
    """

    config: GittinsConfig = field(default_factory=lambda: DEFAULT_GITTINS_CONFIG)
    buckets: List[CostBucket] = field(default_factory=list)
    cost_history: List[float] = field(default_factory=list)
    _initialized: bool = False

    # 历史窗口最大大小
    max_history_size: int = 10000

    def initialize_buckets(self, max_expected_cost: float = 100000.0) -> None:
        """初始化成本 buckets。"""
        if self._initialized:
            return

        n = self.config.num_cost_buckets
        # 使用对数间隔，更好地覆盖长尾分布
        log_edges = np.linspace(0, np.log1p(max_expected_cost), n + 1)
        edges = np.expm1(log_edges)
        edges[0] = 0.0
        edges[-1] = float('inf')

        self.buckets = []
        for i in range(n):
            self.buckets.append(CostBucket(
                bucket_id=i,
                low=float(edges[i]),
                high=float(edges[i + 1]),
                gittins_index=self.config.default_gittins_index,
            ))
        self._initialized = True

    def add_cost_sample(self, cost: float) -> Optional[int]:
        """
        添加成本样本，返回需要刷新的 bucket ID（如果有）。

        Returns:
            需要刷新的 bucket ID，如果不需要刷新则返回 None
        """
        if not self._initialized:
            self.initialize_buckets()

        self.cost_history.append(cost)

        # FIFO 窗口截断
        if len(self.cost_history) > self.max_history_size:
            self.cost_history = self.cost_history[-self.max_history_size:]

        # 找到对应的 bucket
        for bucket in self.buckets:
            if bucket.contains(cost):
                bucket.sample_count += 1
                # 检查是否需要刷新（样本数增加超过阈值）
                if bucket.sample_count - bucket.last_updated_count >= 10:
                    return bucket.bucket_id
                return None

        return None

    def refresh_bucket(self, bucket_id: int) -> float:
        """刷新指定 bucket 的 Gittins Index。"""
        if bucket_id < 0 or bucket_id >= len(self.buckets):
            return self.config.default_gittins_index

        bucket = self.buckets[bucket_id]

        # 获取该 bucket 范围内的样本
        bucket_samples = [c for c in self.cost_history
                         if bucket.low <= c < bucket.high]

        if len(bucket_samples) >= self.config.min_samples_for_distribution:
            bucket.gittins_index = compute_gittins_index_from_samples(
                bucket_samples, config=self.config
            )

        bucket.last_updated_count = bucket.sample_count
        return bucket.gittins_index

    def refresh_all_buckets(self) -> None:
        """刷新所有 buckets 的 Gittins Index。"""
        for bucket in self.buckets:
            self.refresh_bucket(bucket.bucket_id)

    def get_gittins_index_for_cost(self, cost: float) -> float:
        """获取指定成本的 Gittins Index。"""
        if not self._initialized:
            self.initialize_buckets()

        for bucket in self.buckets:
            if bucket.contains(cost):
                return bucket.gittins_index

        return self.config.default_gittins_index

    def get_bucket_stats(self) -> List[Dict[str, Any]]:
        """获取所有 bucket 的统计信息。"""
        return [
            {
                "bucket_id": b.bucket_id,
                "range": f"[{b.low:.1f}, {b.high:.1f})",
                "gittins_index": round(b.gittins_index, 4),
                "sample_count": b.sample_count,
            }
            for b in self.buckets
        ]


def compute_scheduling_priority(
    *,
    predicted_cost_p50: float,
    predicted_cost_p90: float,
    predicted_cost_p95: float,
    cost_std: float,
    confidence_score: float,
    fallback_level: str,
    gittins_cache: Optional[GittinsIndexCache] = None,
    config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
) -> Tuple[float, float]:
    """
    计算调度优先级，结合 Gittins Index 和其他因素。

    Args:
        predicted_cost_p50, p90, p95: 预测成本分位数
        cost_std: 成本标准差
        confidence_score: 置信度分数
        fallback_level: 回退级别
        gittins_cache: Gittins Index 缓存（可选）
        config: Gittins 配置

    Returns:
        (gittins_index, adjusted_priority)
        - gittins_index: 原始 Gittins Index
        - adjusted_priority: 调整后的优先级（越低越优先）
    """
    # 计算基础 Gittins Index
    if gittins_cache is not None:
        base_gittins = gittins_cache.get_gittins_index_for_cost(predicted_cost_p50)
    else:
        base_gittins = compute_gittins_index_from_distribution(
            mean=predicted_cost_p50,
            std=cost_std,
            p50=predicted_cost_p50,
            p90=predicted_cost_p90,
            p95=predicted_cost_p95,
            config=config,
        )

    # 应用惩罚因子
    penalty = 1.0

    # 启发式 fallback 惩罚
    if fallback_level == "heuristic_prior":
        penalty *= config.heuristic_penalty
    elif fallback_level == "global_neighbors":
        penalty *= 1.1  # 轻微惩罚

    # 低置信度惩罚
    if confidence_score < config.low_confidence_threshold:
        penalty *= config.low_confidence_penalty

    adjusted_priority = base_gittins * penalty

    return base_gittins, adjusted_priority


@dataclass
class GittinsSchedulingResult:
    """Gittins Index 调度结果。"""

    gittins_index: float
    adjusted_priority: float
    bucket_id: int
    confidence_penalty_applied: bool
    fallback_penalty_applied: bool


def compute_full_scheduling_metrics(
    *,
    cost_samples: Optional[List[float]] = None,
    predicted_cost_p50: float = 0.0,
    predicted_cost_p90: float = 0.0,
    predicted_cost_p95: float = 0.0,
    cost_mean: float = 0.0,
    cost_std: float = 0.0,
    confidence_score: float = 1.0,
    fallback_level: str = "tenant_neighbors",
    gittins_cache: Optional[GittinsIndexCache] = None,
    config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
) -> GittinsSchedulingResult:
    """
    计算完整的 Gittins Index 调度指标。

    支持从原始样本或分布统计量计算。
    """
    # 计算基础 Gittins Index
    if cost_samples and len(cost_samples) >= config.min_samples_for_distribution:
        base_gittins = compute_gittins_index_from_samples(cost_samples, config=config)
    elif gittins_cache is not None:
        base_gittins = gittins_cache.get_gittins_index_for_cost(predicted_cost_p50)
    else:
        base_gittins = compute_gittins_index_from_distribution(
            mean=cost_mean if cost_mean > 0 else predicted_cost_p50,
            std=cost_std,
            p50=predicted_cost_p50,
            p90=predicted_cost_p90,
            p95=predicted_cost_p95,
            config=config,
        )

    # 确定 bucket
    bucket_id = -1
    if gittins_cache is not None and gittins_cache._initialized:
        for b in gittins_cache.buckets:
            if b.contains(predicted_cost_p50):
                bucket_id = b.bucket_id
                break

    # 应用惩罚
    penalty = 1.0
    fallback_penalty_applied = False
    confidence_penalty_applied = False

    if fallback_level == "heuristic_prior":
        penalty *= config.heuristic_penalty
        fallback_penalty_applied = True
    elif fallback_level == "global_neighbors":
        penalty *= 1.1
        fallback_penalty_applied = True

    if confidence_score < config.low_confidence_threshold:
        penalty *= config.low_confidence_penalty
        confidence_penalty_applied = True

    adjusted_priority = base_gittins * penalty

    return GittinsSchedulingResult(
        gittins_index=base_gittins,
        adjusted_priority=adjusted_priority,
        bucket_id=bucket_id,
        confidence_penalty_applied=confidence_penalty_applied,
        fallback_penalty_applied=fallback_penalty_applied,
    )
