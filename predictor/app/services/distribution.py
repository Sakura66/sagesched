"""
Distribution summaries (percentiles + compact histogram) for token and cost signals.

SageSched 优化：
- 添加分布感知调度指标（变异系数、偏度、尾部风险）
- 支持基于完整分布的调度决策
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def _histogram(vals: list[float], *, n_bins: int = 8) -> dict[str, Any]:
    if not vals:
        return {"n_bins": n_bins, "edges": [], "counts": []}
    arr = np.array(vals, dtype=np.float64)
    counts, edges = np.histogram(arr, bins=n_bins)
    return {
        "n_bins": int(n_bins),
        "edges": [float(x) for x in edges.tolist()],
        "counts": [int(x) for x in counts.tolist()],
    }


def output_tokens_distribution_summary(
    samples: list[float],
    *,
    max_tokens_cap: int,
    histogram_bins: int = 8,
) -> dict[str, Any]:
    """
    Summary of empirical output-token distribution from neighbors.
    Percentiles are clamped to [1, max_tokens_cap] for token integers in API fields;
    histogram uses raw neighbor values before clamp for shape fidelity.
    """
    if not samples:
        return {
            "sample_count": 0,
            "mean": 0.0,
            "std": 0.0,
            "p50": 0.0,
            "p80": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "histogram": _histogram([], n_bins=histogram_bins),
        }

    arr = np.array(samples, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    p50 = _percentile(samples, 50)
    p80 = _percentile(samples, 80)
    p90 = _percentile(samples, 90)
    p95 = _percentile(samples, 95)
    p99 = _percentile(samples, 99)

    def _clamp_tok(x: float) -> float:
        return float(max(1, min(int(round(x)), max_tokens_cap)))

    return {
        "sample_count": len(samples),
        "mean": mean,
        "std": std,
        "p50": _clamp_tok(p50),
        "p80": _clamp_tok(p80),
        "p90": _clamp_tok(p90),
        "p95": _clamp_tok(p95),
        "p99": _clamp_tok(p99),
        "histogram": _histogram(samples, n_bins=histogram_bins),
    }


def cost_distribution_summary(
    cost_samples: list[float],
) -> dict[str, Any]:
    """Percentiles of workload cost samples (no clamping)."""
    if not cost_samples:
        return {
            "mean_cost": 0.0,
            "std_cost": 0.0,
            "p50_cost": 0.0,
            "p80_cost": 0.0,
            "p90_cost": 0.0,
            "p95_cost": 0.0,
            "p99_cost": 0.0,
        }
    arr = np.array(cost_samples, dtype=np.float64)
    return {
        "mean_cost": float(np.mean(arr)),
        "std_cost": float(np.std(arr)),
        "p50_cost": _percentile(cost_samples, 50),
        "p80_cost": _percentile(cost_samples, 80),
        "p90_cost": _percentile(cost_samples, 90),
        "p95_cost": _percentile(cost_samples, 95),
        "p99_cost": _percentile(cost_samples, 99),
    }


# ============================================================================
# SageSched 优化：分布感知调度指标
# ============================================================================


@dataclass
class DistributionMetrics:
    """分布特征指标，用于调度决策。"""

    mean: float = 0.0
    std: float = 0.0
    p50: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0

    # 变异系数 (CV = std / mean)，衡量相对离散程度
    coefficient_of_variation: float = 0.0

    # 尾部比率 (p90 / p50)，衡量尾部风险
    tail_ratio: float = 1.0

    # 偏度，衡量分布不对称性
    skewness: float = 0.0

    # 样本数量
    sample_count: int = 0

    # 分布宽度类别
    distribution_width: str = "narrow"  # narrow, moderate, wide

    def is_narrow_distribution(self) -> bool:
        """分布是否窄（低不确定性，可激进调度）。"""
        return self.distribution_width == "narrow"

    def is_wide_distribution(self) -> bool:
        """分布是否宽（高不确定性，需保守调度）。"""
        return self.distribution_width == "wide"


def compute_distribution_metrics(samples: List[float]) -> DistributionMetrics:
    """
    计算分布特征指标。

    Args:
        samples: 样本列表

    Returns:
        DistributionMetrics 对象
    """
    if not samples:
        return DistributionMetrics()

    arr = np.array(samples, dtype=np.float64)
    n = len(arr)

    mean = float(np.mean(arr))
    std = float(np.std(arr))
    p50 = float(np.percentile(arr, 50))
    p90 = float(np.percentile(arr, 90))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))

    # 变异系数
    cv = std / max(mean, 1e-9)

    # 尾部比率
    tail_ratio = p90 / max(p50, 1e-9)

    # 偏度（三阶中心矩归一化）
    skewness = 0.0
    if std > 1e-9 and n > 2:
        m3 = float(np.mean((arr - mean) ** 3))
        skewness = m3 / (std ** 3)

    # 分布宽度分类
    # 基于 CV 和尾部比率综合判断
    if cv < 0.3 and tail_ratio < 1.5:
        width = "narrow"
    elif cv > 0.7 or tail_ratio > 2.5:
        width = "wide"
    else:
        width = "moderate"

    return DistributionMetrics(
        mean=mean,
        std=std,
        p50=p50,
        p90=p90,
        p95=p95,
        p99=p99,
        coefficient_of_variation=cv,
        tail_ratio=tail_ratio,
        skewness=skewness,
        sample_count=n,
        distribution_width=width,
    )


@dataclass
class SchedulingDistributionSignals:
    """基于分布的调度信号。"""

    # 建议的调度优先级调整因子（1.0 为中性）
    priority_adjustment: float = 1.0

    # 建议的 inflight token 预算调整因子
    budget_adjustment: float = 1.0

    # 是否建议保守调度
    recommend_conservative: bool = False

    # 不确定性等级 (low, medium, high)
    uncertainty_level: str = "medium"

    # 调度策略建议
    strategy_hint: str = "normal"  # normal, aggressive, conservative, cautious


def compute_scheduling_signals_from_distribution(
    metrics: DistributionMetrics,
    *,
    confidence_score: float = 1.0,
    fallback_level: str = "tenant_neighbors",
) -> SchedulingDistributionSignals:
    """
    基于分布特征计算调度信号。

    这是分布感知调度的核心：根据预测的不确定性程度调整调度策略。

    Args:
        metrics: 分布特征指标
        confidence_score: 置信度分数
        fallback_level: 回退级别

    Returns:
        SchedulingDistributionSignals 对象
    """
    # 基础调整因子
    priority_adj = 1.0
    budget_adj = 1.0

    # 1. 基于变异系数调整
    cv = metrics.coefficient_of_variation
    if cv < 0.2:
        # 低变异：可以激进
        priority_adj *= 0.9
        budget_adj *= 0.95
    elif cv > 0.5:
        # 高变异：需要保守
        priority_adj *= 1.2
        budget_adj *= 1.3

    # 2. 基于尾部比率调整
    tr = metrics.tail_ratio
    if tr > 2.0:
        # 重尾分布：增加预算余量
        budget_adj *= 1.2
        priority_adj *= 1.1

    # 3. 基于置信度调整
    if confidence_score < 0.35:
        priority_adj *= 1.3
        budget_adj *= 1.4
    elif confidence_score > 0.7:
        priority_adj *= 0.95
        budget_adj *= 0.95

    # 4. 基于 fallback 级别调整
    if fallback_level == "heuristic_prior":
        priority_adj *= 1.5
        budget_adj *= 1.5
    elif fallback_level == "global_neighbors":
        priority_adj *= 1.1
        budget_adj *= 1.15

    # 确定不确定性等级
    uncertainty = "medium"
    if cv < 0.3 and confidence_score > 0.6:
        uncertainty = "low"
    elif cv > 0.5 or confidence_score < 0.35:
        uncertainty = "high"

    # 确定策略建议
    recommend_conservative = False
    if uncertainty == "high" or fallback_level == "heuristic_prior":
        recommend_conservative = True
        strategy = "conservative"
    elif uncertainty == "low" and confidence_score > 0.7:
        strategy = "aggressive"
    elif metrics.tail_ratio > 2.5:
        strategy = "cautious"
        recommend_conservative = True
    else:
        strategy = "normal"

    return SchedulingDistributionSignals(
        priority_adjustment=round(priority_adj, 4),
        budget_adjustment=round(budget_adj, 4),
        recommend_conservative=recommend_conservative,
        uncertainty_level=uncertainty,
        strategy_hint=strategy,
    )


def compute_full_distribution_analysis(
    output_samples: List[float],
    cost_samples: List[float],
    *,
    confidence_score: float = 1.0,
    fallback_level: str = "tenant_neighbors",
    max_tokens_cap: int = 4096,
    histogram_bins: int = 8,
) -> dict[str, Any]:
    """
    完整的分布分析，包含调度信号。

    Args:
        output_samples: 输出 token 样本
        cost_samples: 成本样本
        confidence_score: 置信度
        fallback_level: 回退级别
        max_tokens_cap: 最大 token 限制
        histogram_bins: 直方图 bin 数

    Returns:
        包含分布摘要和调度信号的字典
    """
    # 基础分布摘要
    token_summary = output_tokens_distribution_summary(
        output_samples,
        max_tokens_cap=max_tokens_cap,
        histogram_bins=histogram_bins,
    )
    cost_summary = cost_distribution_summary(cost_samples)

    # 分布特征
    output_metrics = compute_distribution_metrics(output_samples)
    cost_metrics = compute_distribution_metrics(cost_samples)

    # 调度信号（基于成本分布）
    scheduling_signals = compute_scheduling_signals_from_distribution(
        cost_metrics,
        confidence_score=confidence_score,
        fallback_level=fallback_level,
    )

    return {
        "output_tokens_distribution_summary": token_summary,
        "cost_distribution_summary": cost_summary,
        "output_distribution_metrics": {
            "cv": round(output_metrics.coefficient_of_variation, 4),
            "tail_ratio": round(output_metrics.tail_ratio, 4),
            "skewness": round(output_metrics.skewness, 4),
            "width": output_metrics.distribution_width,
        },
        "cost_distribution_metrics": {
            "cv": round(cost_metrics.coefficient_of_variation, 4),
            "tail_ratio": round(cost_metrics.tail_ratio, 4),
            "skewness": round(cost_metrics.skewness, 4),
            "width": cost_metrics.distribution_width,
        },
        "scheduling_signals": {
            "priority_adjustment": scheduling_signals.priority_adjustment,
            "budget_adjustment": scheduling_signals.budget_adjustment,
            "recommend_conservative": scheduling_signals.recommend_conservative,
            "uncertainty_level": scheduling_signals.uncertainty_level,
            "strategy_hint": scheduling_signals.strategy_hint,
        },
    }
