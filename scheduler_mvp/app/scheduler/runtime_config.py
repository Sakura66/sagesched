"""可调实验参数（调度 + Mock），由 /admin/config 热更新。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Tuple

# Class-agnostic neutral prior for blind scheduling (no usable length information).
BLIND_PRIOR_P50: int = 512
BLIND_PRIOR_P90: int = 1024


@dataclass
class MockCongestionConfig:
    """拥塞敏感 Mock：latency = base_per_token_ms * p50 * factor + jitter。"""

    base_per_token_ms: float = 5.0
    congestion_alpha: float = 0.0
    threshold_tokens: int = 10_000
    threshold_requests: int = 0
    congestion_alpha_requests: float = 0.0
    jitter_ms: int = 50
    diag_seed: int = 0

    def apply_dict(self, d: Dict[str, Any]) -> None:
        aliases = {
            "base_latency_per_token_ms": "base_per_token_ms",
            "congestion_alpha_tokens": "congestion_alpha",
            "congestion_threshold_tokens": "threshold_tokens",
        }
        int_keys = frozenset(
            {"threshold_tokens", "threshold_requests", "jitter_ms", "diag_seed"}
        )
        float_keys = frozenset(
            {"base_per_token_ms", "congestion_alpha", "congestion_alpha_requests"}
        )
        for mk, mv in d.items():
            key = aliases.get(mk, mk)
            if not hasattr(self, key):
                continue
            if key in int_keys:
                setattr(self, key, int(mv))
            elif key in float_keys:
                setattr(self, key, float(mv))
            else:
                setattr(self, key, mv)


@dataclass
class SchedulerRuntimeParams:
    starvation_ms: int = 1500
    micro_delay_short_ms: int = 0
    micro_delay_medium_ms: int = 0
    micro_delay_long_ms: int = 28
    micro_delay_xlong_ms: int = 72
    heavy_reject_backoff_ms: int = 0
    mock: MockCongestionConfig = field(default_factory=MockCongestionConfig)
    # heavy 分层调度（scheduler path）
    tiered_heavy_enabled: bool = True
    heavy_scheduler_mode: str = "wrr"  # wrr | priority | urgency_priority
    heavy_wrr_medium: float = 0.5
    heavy_wrr_long: float = 0.3
    heavy_wrr_xlong: float = 0.2
    heavy_max_inflight_share_xlong: float = 0.3
    heavy_max_inflight_share_long: float = 0.5
    heavy_min_inflight_share_medium: float = 0.2
    heavy_age_promote_ms_1: int = 10_000
    heavy_age_promote_ms_2: int = 30_000
    heavy_burst_dispatch_per_round: int = 0  # 0 = 不限制
    # urgency_priority：slack 越紧、等待越久 → 分数越高（不绕过预算/tier 上限）
    heavy_base_priority_medium: float = 300.0
    heavy_base_priority_long: float = 200.0
    heavy_base_priority_xlong: float = 100.0
    heavy_aging_priority_weight: float = 0.002  # 每 ms 等待
    heavy_urgency_slack_weight: float = 0.001  # 乘以 max(0, -slack)
    # 为 heavy 计算 slack 时估计剩余服务时间（与 mock 同量级）
    heavy_estimated_service_use_p90: bool = False  # True 时用 p90 更保守
    # deadline 仅用于 slack/urgency，不再触发强制插队（见 engine）
    deadline_aware_scheduling_enabled: bool = False
    # 完成保证（scheduler path，仅设置 deadline_at_ms；不再触发 bypass）
    deadline_completion_enabled: bool = False
    # Slowdown-Aware Unified Scheduler 权重
    score_w1_slowdown: float = 1.0
    score_w2_size: float = 0.1
    score_w3_urgency: float = 0.5
    score_reference_cost_fallback: float = 500.0
    score_ablation_no_slowdown: bool = False
    score_ablation_no_size: bool = False
    score_ablation_no_urgency: bool = False
    unified_score_debug: bool = False
    # none | class_only | coarse | oracle; legacy "blind" → class_only (routing + neutral length)
    prior_mode: str = "coarse"
    # Multiplicative perturbation of policy-facing p50/p90 (0 = off). See apply_prediction_noise_to_priors.
    prediction_noise_level: float = 0.0
    # Capacity-Partitioned Scheduler：short vs heavy dispatch 份额
    partition_short_share: float = 0.3
    partition_debug: bool = False
    tc_quantum: int = 200
    sp_window_size: int = 10
    drr_quantum: int = 5000
    adrr_load_low: float = 0.3
    adrr_load_high: float = 0.6
    adrr_share_delta: float = 0.15
    deadline_short_ms: int = 2000
    deadline_medium_ms: int = 5000
    deadline_long_ms: int = 15000
    deadline_xlong_ms_min: int = 60_000
    deadline_xlong_ms_max: int = 120_000
    deadline_safety_margin_ms: int = 5000
    xlong_dispatch_every_k: int = 12  # 0 关闭；每 K 次 heavy 非 xlong 后至少派一次 xlong
    xlong_min_dispatch_ratio: float = 0.0  # >0 且 every_k==0 时用 ceil(1/r) 推导 K

    def merge(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        for k, v in d.items():
            if k == "mock" and isinstance(v, dict):
                self.mock.apply_dict(v)
            elif hasattr(self, k) and k != "mock":
                if k == "prediction_noise_level":
                    setattr(self, k, float(v))
                else:
                    setattr(self, k, v)


def queue_type_from_bucket(bucket: str) -> Literal["interactive", "heavy"]:
    """short → interactive；medium/long/xlong → heavy（固定）。"""
    return "interactive" if bucket == "short" else "heavy"


def reserved_cost_for_bucket(
    prompt_tokens: int, p50: int, p90: int, bucket: str
) -> int:
    pt = max(0, int(prompt_tokens))
    a, b = max(0, int(p50)), max(0, int(p90))
    if bucket == "short":
        return pt + a
    return int(pt + 0.5 * (a + b))


def micro_delay_for_heavy_bucket(cfg: SchedulerRuntimeParams, bucket: str) -> int:
    if bucket == "short":
        return cfg.micro_delay_short_ms
    if bucket == "medium":
        return cfg.micro_delay_medium_ms
    if bucket == "xlong":
        return cfg.micro_delay_xlong_ms
    return cfg.micro_delay_long_ms


EXP_CLASS_BOUNDS: Dict[str, tuple[int, int, int, int, int, int]] = {
    "short": (16, 64, 20, 80, 20, 80),
    "medium": (64, 256, 80, 280, 80, 200),
    "long": (256, 1024, 300, 1100, 200, 600),
    "xlong": (1024, 3000, 1200, 3200, 400, 1200),
}


def det_int(rid: str, lo: int, hi: int) -> int:
    import hashlib

    if lo >= hi:
        return lo
    h = int(hashlib.md5((rid + str(lo) + str(hi)).encode()).hexdigest()[:8], 16)
    return lo + h % (hi - lo + 1)


def mock_output_tokens_from_true_p50(rid: str, true_p50: int) -> int:
    """Match MockProviderClient: output in [true_p50-2, true_p50+10] deterministically."""
    p50 = max(1, int(true_p50))
    lo_o = max(1, p50 - 2)
    hi_o = p50 + 10
    return det_int(rid + "|o", lo_o, hi_o)


def apply_information_ablation(
    rid: str,
    prior_mode: str,
    workload_bucket: str,
    raw_p50: int,
    raw_p90: int,
    raw_risk: float,
) -> Tuple[int, int, float, str]:
    """
    Information ladder for §4.7 experiments (policy-facing only; mock uses sim_workload_p50).

    - none: no class- or length-based structure—single neutral bucket (medium) for routing,
      overload severity, and neutral p50/p90 for allocation/ordering.
    - class_only: true workload bucket (short…xlong) for routing/overload tiers, but neutral
      p50/p90 (no per-request output-length signal for budgeting or scoring).
    - coarse: default semi-clairvoyant priors from workload / predictor.
    - oracle: exact mock output length (upper bound); bucket from workload.
    Legacy prior_mode \"blind\" is treated as class_only.
    """
    pm = str(prior_mode or "coarse").lower()
    if pm == "blind":
        pm = "class_only"
    b = str(workload_bucket or "medium").lower()
    if b not in ("short", "medium", "long", "xlong"):
        b = "medium"

    if pm == "none":
        return BLIND_PRIOR_P50, BLIND_PRIOR_P90, 0.5, "medium"
    if pm == "class_only":
        return BLIND_PRIOR_P50, BLIND_PRIOR_P90, 0.5, b
    if pm == "oracle":
        ex = mock_output_tokens_from_true_p50(rid, raw_p50)
        return ex, ex, float(raw_risk), b
    if pm != "coarse":
        pass
    return int(raw_p50), int(raw_p90), float(raw_risk), b


def det_unit_interval(rid: str, noise_level: float) -> float:
    """Deterministic u in [0, 1) from request id and noise level (reproducible sweeps)."""
    import hashlib

    payload = f"{rid}|prediction_noise|{noise_level:.9f}".encode()
    h = hashlib.md5(payload).hexdigest()
    return int(h[:8], 16) / float(0xFFFFFFFF)


def apply_prediction_noise_to_priors(
    rid: str,
    noise_level: float,
    p50: int,
    p90: int,
) -> Tuple[int, int]:
    """
    Apply symmetric multiplicative error to length priors seen by the scheduler:
    factor in [1-L, 1+L] with L = min(noise_level, 1.0), per request.
    Mock workload scale (sim_workload_p50) is unchanged—noise models wrong predictors only.
    """
    L = float(noise_level)
    if L <= 0.0:
        return int(p50), int(p90)
    L = min(L, 1.0)
    u = det_unit_interval(rid, L)
    factor = 1.0 + (2.0 * u - 1.0) * L
    factor = max(0.05, min(3.0, factor))
    a0 = max(1, int(p50))
    b0 = max(a0, int(p90))
    a = max(1, int(round(a0 * factor)))
    b = max(a, int(round(b0 * factor)))
    return a, b


def apply_experiment_workload_override(
    rid: str,
    exp_class: str,
    prompt_tokens_pred: int,
) -> tuple[str, int, int, int, float]:
    b = EXP_CLASS_BOUNDS.get(exp_class)
    if not b:
        raise ValueError(f"unknown exp_workload_class: {exp_class}")
    p50_lo, p50_hi, p90_lo, p90_hi, pt_lo, pt_hi = b
    p50 = det_int(rid, p50_lo, p50_hi)
    p90 = max(p50, det_int(rid, p90_lo, p90_hi))
    pt = max(int(prompt_tokens_pred), det_int(rid, pt_lo, pt_hi))
    risk = 0.35 if exp_class in ("short", "medium") else 0.55
    return exp_class, pt, p50, p90, risk


def deadline_budget_ms_for_bucket(
    cfg: SchedulerRuntimeParams, rid: str, bucket: str
) -> int:
    """自 submit 起允许的排队+执行预算（ms），用于计算 deadline_at_ms。"""
    b = str(bucket or "medium").lower()
    if b == "short":
        return max(1, int(cfg.deadline_short_ms))
    if b == "medium":
        return max(1, int(cfg.deadline_medium_ms))
    if b == "long":
        return max(1, int(cfg.deadline_long_ms))
    if b == "xlong":
        lo = max(1, int(cfg.deadline_xlong_ms_min))
        hi = max(lo, int(cfg.deadline_xlong_ms_max))
        return det_int(rid, lo, hi)
    return max(1, int(cfg.deadline_medium_ms))


def effective_xlong_dispatch_every_k(cfg: SchedulerRuntimeParams) -> int:
    k = int(cfg.xlong_dispatch_every_k)
    if k > 0:
        return k
    r = float(cfg.xlong_min_dispatch_ratio)
    if r > 0.0:
        return max(1, int(math.ceil(1.0 / r)))
    return 0


def compute_predicted_cost(prompt_tokens: int, expected_output_tokens_p50: int) -> int:
    return max(1, int(prompt_tokens) + max(0, int(expected_output_tokens_p50)))


def compute_unified_score(
    *,
    waiting_ms: int,
    predicted_cost: int,
    normalized_size: float,
    deadline_at_ms: int,
    now_ms: int,
    w1: float = 1.0,
    w2: float = 0.1,
    w3: float = 0.5,
    ablation_no_slowdown: bool = False,
    ablation_no_size: bool = False,
    ablation_no_urgency: bool = False,
) -> float:
    pc = max(1, predicted_cost)
    slowdown_term = 0.0
    if not ablation_no_slowdown:
        slowdown_term = float(waiting_ms) / float(pc)
    size_term = 0.0
    if not ablation_no_size:
        size_term = float(normalized_size)
    urgency = 0.0
    if not ablation_no_urgency and deadline_at_ms > 0:
        slack = float(deadline_at_ms - now_ms - pc)
        urgency = max(0.0, -slack / float(pc))
    return w1 * slowdown_term - w2 * size_term + w3 * urgency


def compute_reference_cost(predicted_costs: list, fallback: float = 500.0) -> float:
    vals = sorted(c for c in predicted_costs if c > 0)
    if not vals:
        return max(1.0, fallback)
    n = len(vals)
    k = (n - 1) * 0.5
    lo = int(k)
    hi = min(lo + 1, n - 1)
    w = k - lo
    return max(1.0, float(vals[lo]) * (1 - w) + float(vals[hi]) * w)
