"""调度域模型（与 predictor 输出对齐）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

QueueType = Literal["interactive", "heavy"]
BudgetPool = Literal["interactive", "heavy"]
RequestStatus = Literal["queued", "dispatched", "completed", "failed"]


@dataclass
class RequestProfile:
    request_id: str
    prompt_tokens: int
    size_bucket: str
    expected_output_tokens_p50: int
    expected_output_tokens_p90: int
    risk_score: float


@dataclass
class ScheduledRequest:
    request_id: str
    profile: RequestProfile
    queue_type: QueueType
    enqueued_at_ms: int
    release_at_ms: int
    promoted: bool = False
    status: RequestStatus = "queued"
    reserved_cost: int = 0
    submit_payload: dict = field(default_factory=dict)
    budget_pool: BudgetPool = "heavy"
    skip_budget_release: bool = False
    next_retry_at_ms: int = 0
    last_budget_mark_ms: int = 0
    accum_budget_wait_ms: int = 0
    accum_backoff_wait_ms: int = 0
    # 派发诊断（hybrid / ablation）
    path_type: str = ""
    entered_queue: bool = False
    dispatch_trigger_source: str = ""
    used_worker_queue: bool = False
    scheduler_mode_at_enqueue: str = ""
    provider_level_at_enqueue: str = ""
    heavy_floor_triggered: bool = False
    heavy_floor_trigger_reason: str = ""
    quota_direct_short: bool = False
    short_scheduled_reason: str = ""
    # 老化：跨 10s 阈值时计一次 age_based_promotions（与 starvation 独立计数）
    age_promotion_recorded: bool = False
    # 完成保证：deadline 为绝对时间戳（ms）；0 表示未启用
    submit_time_ms: int = 0
    deadline_at_ms: int = 0
    deadline_override_triggered: bool = False
    # Slowdown-Aware Unified Scheduler 字段
    predicted_cost: int = 0
    dispatch_score: float = 0.0
    slowdown_at_dispatch: float = 0.0
    normalized_size_at_dispatch: float = 0.0
    urgency_at_dispatch: float = 0.0
    waiting_at_dispatch_ms: int = 0
    # When >0, mock provider uses this nominal output scale for load/latency/output draw
    # (paper workloads with exp_workload_class) so policy priors can be blind/coarse/oracle
    # without changing simulated physics.
    sim_workload_p50: int = 0
