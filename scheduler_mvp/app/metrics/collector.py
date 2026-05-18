"""进程内计数指标（GET /metrics）。"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    k = (n - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, n - 1)
    w = k - lo
    return float(s[lo]) * (1 - w) + float(s[hi]) * w


class MetricsCollector:
    def __init__(self) -> None:
        self.dispatched_total = 0
        self.completed_total = 0
        self.failed_total = 0
        self.rejected_budget_total = 0
        self.promoted_total = 0
        self.short_budget_blocked_total = 0
        self.heavy_budget_blocked_total = 0
        self.retry_count_by_bucket: Dict[str, int] = {
            "short": 0,
            "medium": 0,
            "long": 0,
            "xlong": 0,
        }
        self._i_usage_series: List[Dict[str, Any]] = []
        self._h_usage_series: List[Dict[str, Any]] = []
        self._series_cap = 8_000
        self.path_type_count: Dict[str, int] = defaultdict(int)
        self.dispatch_trigger_count: Dict[str, int] = defaultdict(int)
        self.entered_queue_count_by_bucket: Dict[str, int] = defaultdict(int)
        self.scheduler_heavy_dispatch_by_bucket: Dict[str, int] = defaultdict(int)
        self.age_based_promotions_total: int = 0
        self.deadline_override_dispatch_total: int = 0
        self.deadline_violation_total: int = 0
        self.timeout_count_by_bucket: Dict[str, int] = defaultdict(int)
        self.urgency_score_histogram: Dict[str, int] = defaultdict(int)
        self.slowdown_samples_by_bucket: Dict[str, List[float]] = defaultdict(list)
        self.score_samples_by_bucket: Dict[str, List[float]] = defaultdict(list)
        self.partition_short_dispatch_count: int = 0
        self.partition_heavy_dispatch_count: int = 0
        self.partition_dispatch_by_bucket: Dict[str, int] = defaultdict(int)
        # True capacity partition (token-credit DRR)
        self.tc_dispatch_seq: List[Dict[str, Any]] = []
        self.tc_short_tokens: int = 0
        self.tc_heavy_tokens: int = 0
        self.tc_short_dispatches: int = 0
        self.tc_heavy_dispatches: int = 0
        self.tc_wnd_short_tokens: int = 0
        self.tc_wnd_heavy_tokens: int = 0
        self.tc_wnd_count: int = 0
        self.tc_wnd_size: int = 10
        self.tc_window_shares: List[Dict[str, Any]] = []
        self.tc_credit_series: List[Dict[str, Any]] = []
        self.tc_heavy_ordering_violations: int = 0
        self.tc_heavy_total_picks: int = 0
        # Strict slot-partition
        self.sp_dispatch_seq: List[Dict[str, Any]] = []
        self.sp_short_slots_used: int = 0
        self.sp_heavy_slots_used: int = 0
        self.sp_borrowed_short: int = 0
        self.sp_borrowed_heavy: int = 0
        self.sp_window_records: List[Dict[str, Any]] = []
        self.sp_feasible_violations: int = 0
        self.sp_feasible_total: int = 0
        self.sp_feasible_rank_samples: List[int] = []
        # DRR fair scheduler
        self.drr_short_dispatches: int = 0
        self.drr_heavy_dispatches: int = 0
        self.drr_short_tokens: int = 0
        self.drr_heavy_tokens: int = 0
        self.drr_deficit_series: List[Dict[str, Any]] = []
        self.drr_dispatch_seq: List[Dict[str, Any]] = []
        self.drr_wnd_short_count: int = 0
        self.drr_wnd_heavy_count: int = 0
        self.drr_wnd_idx: int = 0
        self.drr_wnd_size: int = 10
        self.drr_window_shares: List[Dict[str, Any]] = []
        self.drr_idle_rounds: int = 0
        self.drr_total_rounds: int = 0
        self.drr_wc_short_to_heavy: int = 0
        self.drr_wc_heavy_to_short: int = 0
        self.drr_feasible_violations: int = 0
        self.drr_feasible_total: int = 0
        # Adaptive DRR
        self.adrr_effective_share_series: List[Dict[str, Any]] = []
        self.adrr_level_counts: Dict[str, int] = defaultdict(int)
        self.adrr_share_switch_count: int = 0
        self.adrr_last_level: str = ""

    def reset(self) -> None:
        self.dispatched_total = 0
        self.completed_total = 0
        self.failed_total = 0
        self.rejected_budget_total = 0
        self.promoted_total = 0
        self.short_budget_blocked_total = 0
        self.heavy_budget_blocked_total = 0
        self.retry_count_by_bucket = {
            "short": 0,
            "medium": 0,
            "long": 0,
            "xlong": 0,
        }
        self._i_usage_series.clear()
        self._h_usage_series.clear()
        self.path_type_count = defaultdict(int)
        self.dispatch_trigger_count = defaultdict(int)
        self.entered_queue_count_by_bucket = defaultdict(int)
        self.scheduler_heavy_dispatch_by_bucket = defaultdict(int)
        self.age_based_promotions_total = 0
        self.deadline_override_dispatch_total = 0
        self.deadline_violation_total = 0
        self.timeout_count_by_bucket = defaultdict(int)
        self.urgency_score_histogram = defaultdict(int)
        self.slowdown_samples_by_bucket = defaultdict(list)
        self.score_samples_by_bucket = defaultdict(list)
        self.partition_short_dispatch_count = 0
        self.partition_heavy_dispatch_count = 0
        self.partition_dispatch_by_bucket = defaultdict(int)
        self.tc_dispatch_seq = []
        self.tc_short_tokens = 0
        self.tc_heavy_tokens = 0
        self.tc_short_dispatches = 0
        self.tc_heavy_dispatches = 0
        self.tc_wnd_short_tokens = 0
        self.tc_wnd_heavy_tokens = 0
        self.tc_wnd_count = 0
        self.tc_window_shares = []
        self.tc_credit_series = []
        self.tc_heavy_ordering_violations = 0
        self.tc_heavy_total_picks = 0
        self.sp_dispatch_seq = []
        self.sp_short_slots_used = 0
        self.sp_heavy_slots_used = 0
        self.sp_borrowed_short = 0
        self.sp_borrowed_heavy = 0
        self.sp_window_records = []
        self.sp_feasible_violations = 0
        self.sp_feasible_total = 0
        self.sp_feasible_rank_samples = []
        self.drr_short_dispatches = 0
        self.drr_heavy_dispatches = 0
        self.drr_short_tokens = 0
        self.drr_heavy_tokens = 0
        self.drr_deficit_series = []
        self.drr_dispatch_seq = []
        self.drr_wnd_short_count = 0
        self.drr_wnd_heavy_count = 0
        self.drr_wnd_idx = 0
        self.drr_window_shares = []
        self.drr_idle_rounds = 0
        self.drr_total_rounds = 0
        self.drr_wc_short_to_heavy = 0
        self.drr_wc_heavy_to_short = 0
        self.drr_feasible_violations = 0
        self.drr_feasible_total = 0
        self.adrr_effective_share_series = []
        self.adrr_level_counts = defaultdict(int)
        self.adrr_share_switch_count = 0
        self.adrr_last_level = ""

    def record_deadline_override_dispatch(self) -> None:
        self.deadline_override_dispatch_total += 1

    def record_timeout_count_bucket(self, bucket: str) -> None:
        b = str(bucket or "medium")
        self.timeout_count_by_bucket[b] += 1

    def record_deadline_violation(self) -> None:
        self.deadline_violation_total += 1

    def record_partition_dispatch(self, bucket: str) -> None:
        b = str(bucket or "medium")
        if b == "short":
            self.partition_short_dispatch_count += 1
        else:
            self.partition_heavy_dispatch_count += 1
        self.partition_dispatch_by_bucket[b] += 1

    def record_tc_dispatch(
        self, source: str, bucket: str, cost: int, ts_ms: int
    ) -> None:
        cost = max(1, cost)
        is_short = bucket == "short"
        if is_short:
            self.tc_short_tokens += cost
            self.tc_short_dispatches += 1
            self.tc_wnd_short_tokens += cost
        else:
            self.tc_heavy_tokens += cost
            self.tc_heavy_dispatches += 1
            self.tc_wnd_heavy_tokens += cost
        self.tc_wnd_count += 1
        if len(self.tc_dispatch_seq) < 200:
            self.tc_dispatch_seq.append(
                {"seq": len(self.tc_dispatch_seq), "source": source,
                 "bucket": bucket, "cost": cost, "ts_ms": ts_ms}
            )
        if self.tc_wnd_count >= self.tc_wnd_size:
            total = self.tc_wnd_short_tokens + self.tc_wnd_heavy_tokens
            if total > 0:
                self.tc_window_shares.append({
                    "window_idx": len(self.tc_window_shares),
                    "short_token_share": round(self.tc_wnd_short_tokens / total, 6),
                    "heavy_token_share": round(self.tc_wnd_heavy_tokens / total, 6),
                    "short_tokens": self.tc_wnd_short_tokens,
                    "heavy_tokens": self.tc_wnd_heavy_tokens,
                    "dispatches": self.tc_wnd_count,
                })
            self.tc_wnd_short_tokens = 0
            self.tc_wnd_heavy_tokens = 0
            self.tc_wnd_count = 0

    def record_tc_credit(
        self, ts_ms: int, short_credit: float, heavy_credit: float
    ) -> None:
        if len(self.tc_credit_series) < 500:
            self.tc_credit_series.append(
                {"ts_ms": ts_ms,
                 "short_credit": round(short_credit, 2),
                 "heavy_credit": round(heavy_credit, 2)}
            )

    def record_sp_dispatch(self, source: str, bucket: str, borrowed: bool, ts_ms: int) -> None:
        is_short = (bucket == "short")
        if is_short:
            self.sp_short_slots_used += 1
        else:
            self.sp_heavy_slots_used += 1
        if borrowed:
            if is_short:
                self.sp_borrowed_short += 1
            else:
                self.sp_borrowed_heavy += 1
        if len(self.sp_dispatch_seq) < 200:
            self.sp_dispatch_seq.append({
                "seq": len(self.sp_dispatch_seq),
                "source": source,
                "bucket": bucket,
                "borrowed": borrowed,
                "ts_ms": ts_ms,
            })

    def record_sp_window(self, short_used: int, heavy_used: int,
                         short_cap: int, heavy_cap: int, borrowed: int) -> None:
        total = short_used + heavy_used
        self.sp_window_records.append({
            "window_idx": len(self.sp_window_records),
            "short_used": short_used,
            "heavy_used": heavy_used,
            "short_cap": short_cap,
            "heavy_cap": heavy_cap,
            "borrowed": borrowed,
            "total": total,
            "short_slot_share": round(short_used / max(1, total), 6),
            "heavy_slot_share": round(heavy_used / max(1, total), 6),
        })

    def record_drr_dispatch(
        self, source: str, bucket: str, cost: int, ts_ms: int, work_conserving: bool
    ) -> None:
        is_short = (bucket == "short")
        if is_short:
            self.drr_short_dispatches += 1
            self.drr_short_tokens += max(1, cost)
            self.drr_wnd_short_count += 1
        else:
            self.drr_heavy_dispatches += 1
            self.drr_heavy_tokens += max(1, cost)
            self.drr_wnd_heavy_count += 1
        if work_conserving:
            if is_short:
                self.drr_wc_heavy_to_short += 1
            else:
                self.drr_wc_short_to_heavy += 1
        total_wnd = self.drr_wnd_short_count + self.drr_wnd_heavy_count
        if total_wnd >= self.drr_wnd_size:
            self.drr_window_shares.append({
                "window_idx": self.drr_wnd_idx,
                "short_share": round(self.drr_wnd_short_count / max(1, total_wnd), 6),
                "heavy_share": round(self.drr_wnd_heavy_count / max(1, total_wnd), 6),
                "short_count": self.drr_wnd_short_count,
                "heavy_count": self.drr_wnd_heavy_count,
            })
            self.drr_wnd_idx += 1
            self.drr_wnd_short_count = 0
            self.drr_wnd_heavy_count = 0
        if len(self.drr_dispatch_seq) < 200:
            self.drr_dispatch_seq.append({
                "seq": len(self.drr_dispatch_seq), "source": source,
                "bucket": bucket, "cost": cost, "ts_ms": ts_ms,
                "work_conserving": work_conserving,
            })

    def record_drr_deficit(self, ts_ms: int, short_def: float, heavy_def: float) -> None:
        if len(self.drr_deficit_series) < 500:
            self.drr_deficit_series.append({
                "ts_ms": ts_ms,
                "short_deficit": round(short_def, 2),
                "heavy_deficit": round(heavy_def, 2),
            })

    def record_drr_round(self, idle: bool) -> None:
        self.drr_total_rounds += 1
        if idle:
            self.drr_idle_rounds += 1

    def record_adrr_state(
        self, ts_ms: int, level: str, effective_share: float, load: float
    ) -> None:
        self.adrr_level_counts[level] += 1
        if self.adrr_last_level and self.adrr_last_level != level:
            self.adrr_share_switch_count += 1
        self.adrr_last_level = level
        if len(self.adrr_effective_share_series) < 500:
            self.adrr_effective_share_series.append({
                "ts_ms": ts_ms,
                "level": level,
                "effective_share": round(effective_share, 6),
                "load": round(load, 6),
            })

    def record_drr_feasible_pick(self, rank: int, feasible_count: int) -> None:
        self.drr_feasible_total += 1
        if rank != 0:
            self.drr_feasible_violations += 1

    def record_sp_feasible_pick(self, rank: int, feasible_count: int) -> None:
        self.sp_feasible_total += 1
        self.sp_feasible_rank_samples.append(rank)
        if rank != 0:
            self.sp_feasible_violations += 1

    def record_slowdown_sample(self, bucket: str, slowdown: float) -> None:
        b = str(bucket or "medium")
        self.slowdown_samples_by_bucket[b].append(float(slowdown))

    def record_score_sample(self, bucket: str, score: float) -> None:
        b = str(bucket or "medium")
        self.score_samples_by_bucket[b].append(float(score))

    def record_urgency_score_sample(self, score: float) -> None:
        s = float(score)
        if s < 150:
            k = "lt_150"
        elif s < 300:
            k = "150_300"
        elif s < 500:
            k = "300_500"
        elif s < 2000:
            k = "500_2000"
        else:
            k = "ge_2000"
        self.urgency_score_histogram[k] += 1

    def record_dispatch_path(
        self,
        *,
        path_type: str,
        trigger: str,
        size_bucket: str,
        entered_queue: bool,
    ) -> None:
        self.path_type_count[path_type] += 1
        self.dispatch_trigger_count[trigger] += 1
        if entered_queue:
            self.entered_queue_count_by_bucket[size_bucket] += 1
        if entered_queue and size_bucket in ("medium", "long", "xlong"):
            self.scheduler_heavy_dispatch_by_bucket[size_bucket] += 1

    def record_budget_usage_sample(
        self, ts_ms: int, interactive_cur: int, heavy_cur: int
    ) -> None:
        if len(self._i_usage_series) >= self._series_cap:
            return
        self._i_usage_series.append(
            {"ts_ms": ts_ms, "interactive_reserved_tokens": interactive_cur}
        )
        self._h_usage_series.append(
            {"ts_ms": ts_ms, "heavy_reserved_tokens": heavy_cur}
        )

    def snapshot(
        self,
        *,
        interactive_queue_size: int,
        heavy_queue_size: int,
        interactive_reserved_tokens: int,
        heavy_reserved_tokens: int,
        interactive_max_tokens: int,
        heavy_max_tokens: int,
        include_series: bool = True,
        adaptive: dict | None = None,
        structure_ablation: dict | None = None,
        dispatch_diagnostics: dict | None = None,
        tiered_scheduler: dict | None = None,
        completion_guarantee: dict | None = None,
    ) -> dict:
        out = {
            "interactive_queue_size": interactive_queue_size,
            "heavy_queue_size": heavy_queue_size,
            "interactive_reserved_tokens": interactive_reserved_tokens,
            "heavy_reserved_tokens": heavy_reserved_tokens,
            "interactive_max_tokens": interactive_max_tokens,
            "heavy_max_tokens": heavy_max_tokens,
            "inflight_tokens": interactive_reserved_tokens + heavy_reserved_tokens,
            "max_inflight_tokens": interactive_max_tokens + heavy_max_tokens,
            "dispatched_count": self.dispatched_total,
            "completed_count": self.completed_total,
            "failed_count": self.failed_total,
            "rejected_budget_count": self.rejected_budget_total,
            "promoted_count": self.promoted_total,
            "short_budget_blocked_count": self.short_budget_blocked_total,
            "heavy_budget_blocked_count": self.heavy_budget_blocked_total,
            "retry_count_by_bucket": dict(self.retry_count_by_bucket),
            "path_type_count": dict(self.path_type_count),
            "dispatch_trigger_count": dict(self.dispatch_trigger_count),
            "entered_queue_count_by_bucket": dict(self.entered_queue_count_by_bucket),
        }
        if include_series:
            out["interactive_budget_usage_over_time"] = list(self._i_usage_series)
            out["heavy_budget_usage_over_time"] = list(self._h_usage_series)
        if adaptive is not None:
            out["adaptive"] = dict(adaptive)
        if structure_ablation is not None:
            out["structure_ablation"] = dict(structure_ablation)
        if dispatch_diagnostics is not None:
            out["dispatch_diagnostics"] = dict(dispatch_diagnostics)
        if tiered_scheduler is not None:
            out["tiered_scheduler"] = dict(tiered_scheduler)
        if completion_guarantee is not None:
            out["completion_guarantee"] = dict(completion_guarantee)
        slowdown_agg: Dict[str, Any] = {}
        for bk in ("short", "medium", "long", "xlong"):
            vals = self.slowdown_samples_by_bucket.get(bk)
            if vals:
                slowdown_agg[bk] = {
                    "mean": round(sum(vals) / len(vals), 6),
                    "p95": round(_pct(vals, 95), 6),
                    "count": len(vals),
                }
        all_sd = [v for vs in self.slowdown_samples_by_bucket.values() for v in vs]
        if all_sd:
            slowdown_agg["global"] = {
                "mean": round(sum(all_sd) / len(all_sd), 6),
                "p95": round(_pct(all_sd, 95), 6),
                "count": len(all_sd),
            }
        score_agg: Dict[str, Any] = {}
        for bk in ("short", "medium", "long", "xlong"):
            vals = self.score_samples_by_bucket.get(bk)
            if vals:
                score_agg[bk] = {
                    "mean": round(sum(vals) / len(vals), 6),
                    "p95": round(_pct(vals, 95), 6),
                    "min": round(min(vals), 6),
                    "max": round(max(vals), 6),
                }
        if slowdown_agg:
            out["slowdown_at_dispatch"] = slowdown_agg
        if score_agg:
            out["score_distribution_by_bucket"] = score_agg
        pt = self.partition_short_dispatch_count + self.partition_heavy_dispatch_count
        if pt > 0:
            out["partition"] = {
                "short_dispatch_count": self.partition_short_dispatch_count,
                "heavy_dispatch_count": self.partition_heavy_dispatch_count,
                "total_dispatch_count": pt,
                "actual_short_dispatch_share": round(
                    float(self.partition_short_dispatch_count) / float(pt), 6
                ),
                "actual_heavy_dispatch_share": round(
                    float(self.partition_heavy_dispatch_count) / float(pt), 6
                ),
                "dispatch_count_by_bucket": dict(self.partition_dispatch_by_bucket),
            }
        sp_total = self.sp_short_slots_used + self.sp_heavy_slots_used
        if sp_total > 0 or self.sp_dispatch_seq:
            out["strict_partition"] = {
                "short_slots_used": self.sp_short_slots_used,
                "heavy_slots_used": self.sp_heavy_slots_used,
                "total_dispatches": sp_total,
                "actual_short_slot_share": round(
                    self.sp_short_slots_used / max(1, sp_total), 6
                ),
                "actual_heavy_slot_share": round(
                    self.sp_heavy_slots_used / max(1, sp_total), 6
                ),
                "borrowed_short": self.sp_borrowed_short,
                "borrowed_heavy": self.sp_borrowed_heavy,
                "borrowed_total": self.sp_borrowed_short + self.sp_borrowed_heavy,
                "dispatch_sequence_sample": self.sp_dispatch_seq[:100],
                "window_records": list(self.sp_window_records),
                "feasible_ordering_violations": self.sp_feasible_violations,
                "feasible_total_picks": self.sp_feasible_total,
                "feasible_violation_rate": round(
                    self.sp_feasible_violations / max(1, self.sp_feasible_total), 6
                ),
                "feasible_rank_samples": self.sp_feasible_rank_samples[:100],
            }
        drr_total_d = self.drr_short_dispatches + self.drr_heavy_dispatches
        if drr_total_d > 0 or self.drr_dispatch_seq:
            out["drr_fair"] = {
                "short_dispatch_count": self.drr_short_dispatches,
                "heavy_dispatch_count": self.drr_heavy_dispatches,
                "total_dispatches": drr_total_d,
                "actual_short_dispatch_share": round(
                    self.drr_short_dispatches / max(1, drr_total_d), 6
                ),
                "actual_heavy_dispatch_share": round(
                    self.drr_heavy_dispatches / max(1, drr_total_d), 6
                ),
                "short_tokens_dispatched": self.drr_short_tokens,
                "heavy_tokens_dispatched": self.drr_heavy_tokens,
                "dispatch_sequence_sample": self.drr_dispatch_seq[:100],
                "rolling_window_shares": list(self.drr_window_shares),
                "deficit_over_time": list(self.drr_deficit_series),
                "idle_rounds": self.drr_idle_rounds,
                "total_rounds": self.drr_total_rounds,
                "idle_round_rate": round(
                    self.drr_idle_rounds / max(1, self.drr_total_rounds), 6
                ),
                "work_conserving_short_to_heavy": self.drr_wc_short_to_heavy,
                "work_conserving_heavy_to_short": self.drr_wc_heavy_to_short,
                "feasible_ordering_violations": self.drr_feasible_violations,
                "feasible_total_picks": self.drr_feasible_total,
                "feasible_violation_rate": round(
                    self.drr_feasible_violations / max(1, self.drr_feasible_total), 6
                ),
            }
        if self.adrr_effective_share_series or self.adrr_level_counts:
            out["adaptive_drr"] = {
                "effective_share_over_time": list(self.adrr_effective_share_series),
                "level_counts": dict(self.adrr_level_counts),
                "share_switch_count": self.adrr_share_switch_count,
            }
        tc_total = self.tc_short_tokens + self.tc_heavy_tokens
        if tc_total > 0 or self.tc_dispatch_seq:
            out["true_capacity"] = {
                "short_tokens_dispatched": self.tc_short_tokens,
                "heavy_tokens_dispatched": self.tc_heavy_tokens,
                "actual_short_token_share": round(
                    self.tc_short_tokens / max(1, tc_total), 6
                ),
                "actual_heavy_token_share": round(
                    self.tc_heavy_tokens / max(1, tc_total), 6
                ),
                "short_dispatch_count": self.tc_short_dispatches,
                "heavy_dispatch_count": self.tc_heavy_dispatches,
                "dispatch_sequence_sample": self.tc_dispatch_seq[:100],
                "window_shares": list(self.tc_window_shares),
                "credit_balance_over_time": list(self.tc_credit_series),
                "heavy_ordering_violations": self.tc_heavy_ordering_violations,
                "heavy_total_picks": self.tc_heavy_total_picks,
            }
        return out
