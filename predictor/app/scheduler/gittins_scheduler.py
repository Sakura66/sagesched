"""
基于 Gittins Index 的调度器。

根据 SageSched 论文实现：
- 使用 Gittins Index 作为优先级（越低越优先）
- 支持分布感知调度
- 动态 bucket 刷新
- 与现有 TwoQueueScheduler 兼容的接口
"""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.scheduler.gittins import (
    DEFAULT_GITTINS_CONFIG,
    GittinsConfig,
    GittinsIndexCache,
    compute_full_scheduling_metrics,
)
from app.scheduler.policies import DEFAULT_POLICY, SchedulerPolicy, compute_adaptive_budget
from app.services.distribution import (
    SchedulingDistributionSignals,
    compute_distribution_metrics,
    compute_scheduling_signals_from_distribution,
)

logger = logging.getLogger(__name__)


@dataclass
class GittinsRequestProfile:
    """带有 Gittins Index 的请求 profile。"""

    request_id: str
    prompt_tokens: int
    max_tokens: int
    size_bucket: str
    expected_output_tokens_p50: int
    expected_output_tokens_p90: int
    risk_score: float
    prompt: str = ""

    # 预测的成本分布
    predicted_cost_p50: float = 0.0
    predicted_cost_p90: float = 0.0
    predicted_cost_p95: float = 0.0
    cost_mean: float = 0.0
    cost_std: float = 0.0

    # 置信度和 fallback 信息
    confidence_score: float = 1.0
    fallback_level: str = "tenant_neighbors"

    # Gittins Index 相关
    gittins_index: float = 1.0
    adjusted_priority: float = 1.0
    bucket_id: int = -1

    # 分布感知调度信号
    priority_adjustment: float = 1.0
    budget_adjustment: float = 1.0
    uncertainty_level: str = "medium"
    strategy_hint: str = "normal"

    def effective_priority(self) -> float:
        """计算最终的调度优先级（越低越优先）。"""
        return self.adjusted_priority * self.priority_adjustment

    def effective_token_cost(self, policy: SchedulerPolicy = DEFAULT_POLICY) -> int:
        """计算调整后的 token 成本估计。"""
        base = max(
            self.expected_output_tokens_p90,
            self.expected_output_tokens_p50,
            policy.min_token_cost,
        )
        adjusted = int(base * self.budget_adjustment)
        return max(policy.min_token_cost, adjusted)


@dataclass
class _GittinsQueued:
    """队列中的请求，按 Gittins Index 排序。"""

    profile: GittinsRequestProfile
    enqueued_at_ms: int
    available_at_ms: int
    # 用于堆排序的优先级（越小越优先）
    priority: float = field(default=1.0)

    def __lt__(self, other: "_GittinsQueued") -> bool:
        # 优先级低的排前面
        if self.priority != other.priority:
            return self.priority < other.priority
        # 优先级相同时，先到的优先
        return self.enqueued_at_ms < other.enqueued_at_ms


class GittinsScheduler:
    """
    基于 Gittins Index 的调度器。

    特点：
    - 使用 Gittins Index 优先级队列（非双队列）
    - 支持分布感知的优先级和预算调整
    - 动态 bucket 刷新
    - 饥饿保护机制
    """

    def __init__(
        self,
        policy: SchedulerPolicy = DEFAULT_POLICY,
        gittins_config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
        *,
        concurrency: int = 8,
        model_p90: float = 0.0,
    ) -> None:
        self._policy = policy
        self._gittins_config = gittins_config
        self._gittins_cache = GittinsIndexCache(config=gittins_config)
        self._gittins_cache.initialize_buckets()
        self._token_budget = compute_adaptive_budget(
            concurrency, model_p90, policy=policy,
        )

        self._now_ms: int = 0
        self._queue: List[_GittinsQueued] = []  # 优先级队列（堆）
        self._free_slots: int = 0
        self._inflight_tokens: int = 0

        # 统计信息
        self._total_enqueued: int = 0
        self._total_dispatched: int = 0
        self._starvation_promotions: int = 0

    @property
    def now_ms(self) -> int:
        return self._now_ms

    def set_resources(self, free_slots: int, inflight_tokens: int) -> None:
        """设置当前可用资源。"""
        self._free_slots = max(0, int(free_slots))
        self._inflight_tokens = max(0, int(inflight_tokens))

    def enqueue(
        self,
        profile: GittinsRequestProfile,
        now_ms: Optional[int] = None,
    ) -> None:
        """将请求加入队列。"""
        t = self._now_ms if now_ms is None else int(now_ms)

        # 计算 Gittins Index 和分布感知信号
        self._compute_scheduling_metrics(profile)

        # 根据 uncertainty 和 strategy_hint 决定可用时间
        avail = t
        if profile.strategy_hint == "conservative":
            # 保守策略：添加小延迟
            avail = t + 50
        elif profile.strategy_hint == "cautious":
            avail = t + 30

        queued = _GittinsQueued(
            profile=profile,
            enqueued_at_ms=t,
            available_at_ms=avail,
            priority=profile.effective_priority(),
        )
        heapq.heappush(self._queue, queued)
        self._total_enqueued += 1

        # 更新 Gittins cache
        if profile.predicted_cost_p50 > 0:
            bucket_to_refresh = self._gittins_cache.add_cost_sample(
                profile.predicted_cost_p50
            )
            if bucket_to_refresh is not None:
                self._gittins_cache.refresh_bucket(bucket_to_refresh)

        logger.debug(
            "enqueue id=%s gittins=%.4f priority=%.4f strategy=%s",
            profile.request_id,
            profile.gittins_index,
            profile.effective_priority(),
            profile.strategy_hint,
        )

    def _compute_scheduling_metrics(self, profile: GittinsRequestProfile) -> None:
        """计算请求的调度指标。"""
        # 计算 Gittins Index
        gittins_result = compute_full_scheduling_metrics(
            predicted_cost_p50=profile.predicted_cost_p50,
            predicted_cost_p90=profile.predicted_cost_p90,
            predicted_cost_p95=profile.predicted_cost_p95,
            cost_mean=profile.cost_mean,
            cost_std=profile.cost_std,
            confidence_score=profile.confidence_score,
            fallback_level=profile.fallback_level,
            gittins_cache=self._gittins_cache,
            config=self._gittins_config,
        )

        profile.gittins_index = gittins_result.gittins_index
        profile.adjusted_priority = gittins_result.adjusted_priority
        profile.bucket_id = gittins_result.bucket_id

        # 计算分布感知调度信号
        cost_metrics = compute_distribution_metrics([
            profile.predicted_cost_p50,
            profile.predicted_cost_p90,
            profile.predicted_cost_p95,
        ])

        signals = compute_scheduling_signals_from_distribution(
            cost_metrics,
            confidence_score=profile.confidence_score,
            fallback_level=profile.fallback_level,
        )

        profile.priority_adjustment = signals.priority_adjustment
        profile.budget_adjustment = signals.budget_adjustment
        profile.uncertainty_level = signals.uncertainty_level
        profile.strategy_hint = signals.strategy_hint

    def tick(self, now_ms: int) -> None:
        """推进时钟，处理饥饿提升。"""
        self._now_ms = int(now_ms)

        # 检查饥饿的请求并提升优先级
        updated = False
        for queued in self._queue:
            wait_time = self._now_ms - queued.enqueued_at_ms
            if wait_time >= self._policy.starve_after_ms:
                # 饥饿提升：大幅降低优先级值
                old_priority = queued.priority
                queued.priority *= 0.1  # 优先级提升 10 倍
                queued.available_at_ms = self._now_ms
                self._starvation_promotions += 1
                updated = True
                logger.debug(
                    "starvation promote id=%s priority %.4f->%.4f",
                    queued.profile.request_id,
                    old_priority,
                    queued.priority,
                )

        # 如果有更新，重新堆化
        if updated:
            heapq.heapify(self._queue)

    def get_dispatchable_requests(self) -> List[GittinsRequestProfile]:
        """获取可派发的请求列表。"""
        out: List[GittinsRequestProfile] = []
        slots = self._free_slots
        tok = self._inflight_tokens
        cap = self._token_budget
        now = self._now_ms

        # 收集所有可派发的请求
        temp_queue: List[_GittinsQueued] = []

        while self._queue and slots > 0:
            queued = heapq.heappop(self._queue)

            # 检查是否可用
            if queued.available_at_ms > now:
                temp_queue.append(queued)
                continue

            # 检查预算
            cost = queued.profile.effective_token_cost(self._policy)
            if tok + cost > cap:
                temp_queue.append(queued)
                continue

            # 可以派发
            out.append(queued.profile)
            slots -= 1
            tok += cost
            self._total_dispatched += 1

        # 将未派发的请求放回队列
        for q in temp_queue:
            heapq.heappush(self._queue, q)

        return out

    def get_stats(self) -> Dict[str, Any]:
        """获取调度器统计信息。"""
        return {
            "queue_length": len(self._queue),
            "total_enqueued": self._total_enqueued,
            "total_dispatched": self._total_dispatched,
            "starvation_promotions": self._starvation_promotions,
            "gittins_cache_stats": self._gittins_cache.get_bucket_stats(),
        }


def profile_to_gittins_profile(
    request_id: str,
    pred: Dict[str, Any],
    row: Dict[str, Any],
) -> GittinsRequestProfile:
    """从预测结果创建 GittinsRequestProfile。"""
    return GittinsRequestProfile(
        request_id=request_id,
        prompt_tokens=int(row.get("prompt_tokens", 0)),
        max_tokens=int(row.get("max_tokens", 512)),
        size_bucket=pred.get("size_bucket", "medium"),
        expected_output_tokens_p50=pred.get("expected_output_tokens_p50", 64),
        expected_output_tokens_p90=pred.get("expected_output_tokens_p90", 128),
        risk_score=float(pred.get("risk_score", 0.5)),
        prompt=str(row.get("prompt", ""))[:200],
        predicted_cost_p50=float(pred.get("predicted_cost_p50", 0.0)),
        predicted_cost_p90=float(pred.get("predicted_cost_p90", 0.0)),
        predicted_cost_p95=float(pred.get("predicted_cost_p95", 0.0)),
        cost_mean=float(pred.get("cost_distribution_summary", {}).get("mean_cost", 0.0)),
        cost_std=float(pred.get("cost_distribution_summary", {}).get("std_cost", 0.0)),
        confidence_score=float(pred.get("confidence_score", 1.0)),
        fallback_level=str(pred.get("fallback_level", "tenant_neighbors")),
    )
