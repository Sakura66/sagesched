"""
调度策略参数 v2：自适应容量管理。

核心改变：
- 废弃绝对 token budget（12000），改为相对于并发度的自适应 budget
- budget = concurrency × per_slot_budget
- per_slot_budget 从 model 历史 P90 自动计算
- heavy 分类改为相对于 model 输出分布，不是绝对阈值
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class SchedulerPolicy:
    """调度策略参数。"""

    # ── heavy 分类 ──
    # risk 超过阈值 → heavy 队列
    risk_heavy_threshold: float = 0.48
    heavy_buckets: frozenset = frozenset({"long", "xlong"})

    # ── 容量管理（自适应） ──
    # 每个并发槽的 token 预算 = model_p90 × headroom_factor
    # 未知 model 时用 default_per_slot_tokens 兜底
    headroom_factor: float = 1.2
    default_per_slot_tokens: int = 3000

    # 绝对上限（防止极端情况），设为 0 表示不限
    max_inflight_token_budget: int = 0

    # 单条请求至少预留的 token（防止 0）
    min_token_cost: int = 16

    # ── 微延迟 ──
    micro_delay_heavy_ms_min: int = 20
    micro_delay_heavy_ms_max: int = 100

    # ── 饥饿保护 ──
    starve_after_ms: int = 10_000

    # ── 置信度调整 ──
    simulator_v2_low_confidence: float = 0.35

    # ── 兼容旧版：如果设了 inflight_token_budget > 0，走固定 budget 模式 ──
    inflight_token_budget: int = 0


def compute_adaptive_budget(
    concurrency: int,
    model_p90: float,
    *,
    policy: SchedulerPolicy = None,
) -> int:
    """
    自适应 token budget = concurrency × per_slot_budget。

    per_slot_budget = model_p90 × headroom_factor

    如果 policy.inflight_token_budget > 0，退回固定模式（向后兼容）。
    """
    if policy is None:
        policy = DEFAULT_POLICY

    # 兼容旧版固定 budget
    if policy.inflight_token_budget > 0:
        return policy.inflight_token_budget

    per_slot = max(
        policy.min_token_cost,
        int(model_p90 * policy.headroom_factor) if model_p90 > 0
        else policy.default_per_slot_tokens,
    )
    budget = concurrency * per_slot

    if policy.max_inflight_token_budget > 0:
        budget = min(budget, policy.max_inflight_token_budget)

    return budget


DEFAULT_POLICY = SchedulerPolicy()


def token_cost_for_budget(
    expected_output_tokens_p90: int,
    expected_output_tokens_p50: int,
    *,
    policy: SchedulerPolicy = DEFAULT_POLICY,
) -> int:
    """占用 inflight 预算的估计值：优先 p90，与调度器一致。"""
    v = int(expected_output_tokens_p90)
    if v < policy.min_token_cost:
        v = max(int(expected_output_tokens_p50), policy.min_token_cost)
    return v


def token_cost_for_budget_v2(
    expected_output_tokens_p90: int,
    expected_output_tokens_p50: int,
    *,
    confidence_score: float,
    fallback_level: str,
    policy: SchedulerPolicy = DEFAULT_POLICY,
) -> int:
    """v2: 低置信度 / 启发式回退时保守放大。"""
    base = token_cost_for_budget(
        expected_output_tokens_p90,
        expected_output_tokens_p50,
        policy=policy,
    )
    mult = 1.0
    if fallback_level == "heuristic_prior":
        mult *= 1.45
    elif fallback_level == "global_neighbors":
        mult *= 1.12
    if confidence_score < policy.simulator_v2_low_confidence:
        mult *= 1.28
    return max(policy.min_token_cost, int(base * mult))


def is_heavy_profile(
    size_bucket: str,
    risk_score: float,
    *,
    policy: SchedulerPolicy = DEFAULT_POLICY,
) -> bool:
    if size_bucket in policy.heavy_buckets:
        return True
    if risk_score >= policy.risk_heavy_threshold:
        return True
    return False


def micro_delay_ms_for_heavy(request_id: str, *, policy: SchedulerPolicy = DEFAULT_POLICY) -> int:
    """同一 request_id 每次得到相同延迟，保证回放可重复。"""
    h = hash(request_id)
    span = policy.micro_delay_heavy_ms_max - policy.micro_delay_heavy_ms_min + 1
    return policy.micro_delay_heavy_ms_min + (abs(h) % span)
