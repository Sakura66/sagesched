"""
调度核心：short-first QoS，双预算（interactive / heavy），heavy budget reject 可 backoff。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.dispatcher.congestion_state import CongestionState
from app.dispatcher.provider_client import MockProviderClient
from app.dispatcher.worker import DispatchWorker
from app.metrics.collector import MetricsCollector
from app.predictor_client.client import PredictorClient
from app.scheduler.budget import DualTokenBudget
from app.scheduler.congestion_controller import AdaptiveModeParams, CongestionController
from app.scheduler.models import RequestProfile, ScheduledRequest
from app.scheduler.runtime_config import (
    SchedulerRuntimeParams,
    apply_experiment_workload_override,
    apply_information_ablation,
    apply_prediction_noise_to_priors,
    compute_predicted_cost,
    compute_reference_cost,
    compute_unified_score,
    deadline_budget_ms_for_bucket,
    effective_xlong_dispatch_every_k,
    micro_delay_for_heavy_bucket,
    queue_type_from_bucket,
    reserved_cost_for_bucket,
)
from app.scheduler.overload_controller import OverloadController, OverloadSignals, SLO_DEADLINE_MS
from app.scheduler.queues import DualQueues
from app.storage.event_store import EventStore
from app.storage.request_repo import RequestRepository
from settings import Settings

logger = logging.getLogger(__name__)

_PREDICT_KEYS = frozenset(
    {
        "prompt",
        "max_tokens",
        "temperature",
        "provider",
        "model",
        "stream",
        "task_type",
    }
)


def _sanitize_client_request_id(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if len(s) < 4 or len(s) > 128:
        raise ValueError("client_request_id 长度须在 4~128")
    if not re.match(r"^[a-zA-Z0-9_-]+$", s):
        raise ValueError("client_request_id 仅允许字母数字、_、-")
    return s


def _predict_body(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {k: payload[k] for k in _PREDICT_KEYS if k in payload}


_DBG_LOG_PATH = os.environ.get("SAGESCHED_DEBUG_LOG", "")


def _agent_dbg(hypothesis_id: str, location: str, message: str, data: Dict[str, Any]) -> None:
    # region agent log
    if not _DBG_LOG_PATH:
        return
    try:
        with open(_DBG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "sessionId": "e8d3ba",
                        "hypothesisId": hypothesis_id,
                        "location": location,
                        "message": message,
                        "data": data,
                        "timestamp": int(time.time() * 1000),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    except Exception:
        pass
    # endregion


def _bump_budget_wait(r: ScheduledRequest, now: int) -> None:
    m = r.last_budget_mark_ms
    if now > m:
        r.accum_budget_wait_ms += now - m
    r.last_budget_mark_ms = now


class SchedulerEngine:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient) -> None:
        self._settings = settings
        self._predictor = PredictorClient(settings.predictor_base_url, http_client)
        self._budget = DualTokenBudget(
            settings.interactive_inflight_tokens,
            settings.heavy_inflight_tokens,
        )
        self._runtime = SchedulerRuntimeParams()
        self._congestion = CongestionState()
        self._queues = DualQueues()
        self._repo = RequestRepository()
        self._events = EventStore()
        self._metrics = MetricsCollector()
        self._provider = MockProviderClient(self._congestion, self._runtime)
        self._congestion_ctrl = CongestionController()
        self._adaptive_enabled = False
        self._structure_ablation_mode: Optional[str] = None
        self._dispatch_mode: str = "default"
        self._hybrid_short_load_max: float = 0.85
        self._worker = DispatchWorker(
            self._budget,
            self._events,
            self._metrics,
            self._provider,
            on_after_budget_release=self._on_worker_budget_released,
            on_task_complete=self._on_dispatch_task_complete,
        )
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._use_provider_adaptive: bool = False
        self._direct_short_inflight: int = 0
        self._direct_short_inflight_peak: int = 0
        self._consecutive_direct_short: int = 0
        self._last_scheduler_dispatch_ms: int = 0
        self._scheduler_path_dispatch_total: int = 0
        self._heavy_floor_trigger_total: int = 0
        self._heavy_floor_reason_counts: Dict[str, int] = defaultdict(int)
        self._quota_direct_short_load_threshold: float = 0.8
        self._quota_max_direct_short_inflight: int = 4
        self._quota_heavy_floor_after_k: int = 4
        self._quota_heavy_floor_max_wait_ms: int = 500
        self._quota_heavy_floor_silence_ms: int = 100
        self._oldest_scheduler_age_samples: List[int] = []
        self._submitted_total: int = 0
        self._heavy_non_xlong_streak: int = 0
        self._partition_short_credits: float = 0.0
        self._partition_heavy_credits: float = 0.0
        self._tc_short_credit: float = 0.0
        self._tc_heavy_credit: float = 0.0
        self._sp_wnd_short_remaining: int = 0
        self._sp_wnd_heavy_remaining: int = 0
        self._sp_wnd_dispatched: int = 0
        self._sp_wnd_borrowed: int = 0
        self._drr_short_deficit: float = 0.0
        self._drr_heavy_deficit: float = 0.0
        self._overload = OverloadController()
        self._olc_deferred: List[Dict[str, Any]] = []
        self._olc_reject_total: int = 0
        self._olc_defer_total: int = 0
        self._olc_recent_latencies: List[float] = []
        self._sync_heavy_tier_caps()

    def _sync_heavy_tier_caps(self) -> None:
        if not self._runtime.tiered_heavy_enabled:
            self._budget.set_heavy_tier_caps(1.0, 1.0, 0.0)
        else:
            self._budget.set_heavy_tier_caps(
                self._runtime.heavy_max_inflight_share_xlong,
                self._runtime.heavy_max_inflight_share_long,
                self._runtime.heavy_min_inflight_share_medium,
            )

    def _heavy_dispatch_kw(self, now_ms: int) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "tiered_enabled": self._runtime.tiered_heavy_enabled,
            "mode": self._runtime.heavy_scheduler_mode,
            "w_medium": self._runtime.heavy_wrr_medium,
            "w_long": self._runtime.heavy_wrr_long,
            "w_xlong": self._runtime.heavy_wrr_xlong,
        }
        if self._runtime.heavy_scheduler_mode == "urgency_priority":
            d["priority_key"] = lambda r: self._heavy_priority_score(r, now_ms)
        return d

    def _estimated_remaining_service_ms(self, r: ScheduledRequest) -> int:
        p = r.profile
        bpt = float(self._runtime.mock.base_per_token_ms)
        tok = max(0, int(p.prompt_tokens))
        if self._runtime.heavy_estimated_service_use_p90:
            out = max(0, int(p.expected_output_tokens_p90))
        else:
            out = max(0, int(p.expected_output_tokens_p50))
        return max(1, int((tok + out) * bpt))

    def _heavy_priority_score(self, r: ScheduledRequest, now_ms: int) -> float:
        bk = r.profile.size_bucket
        if bk == "medium":
            base = float(self._runtime.heavy_base_priority_medium)
        elif bk == "long":
            base = float(self._runtime.heavy_base_priority_long)
        elif bk == "xlong":
            base = float(self._runtime.heavy_base_priority_xlong)
        else:
            base = 150.0
        wait = max(0, now_ms - r.enqueued_at_ms)
        aging = wait * float(self._runtime.heavy_aging_priority_weight)
        urgency = 0.0
        if r.deadline_at_ms > 0:
            est = self._estimated_remaining_service_ms(r)
            slack = float(r.deadline_at_ms - now_ms - est)
            urgency = max(0.0, -slack) * float(self._runtime.heavy_urgency_slack_weight)
        return base + aging + urgency

    def _unified_score(self, r: ScheduledRequest, now_ms: int, ref_cost: float) -> float:
        wait = max(0, now_ms - r.enqueued_at_ms)
        pc = max(1, r.predicted_cost)
        ns = float(pc) / max(1.0, ref_cost)
        return compute_unified_score(
            waiting_ms=wait,
            predicted_cost=pc,
            normalized_size=ns,
            deadline_at_ms=r.deadline_at_ms,
            now_ms=now_ms,
            w1=float(self._runtime.score_w1_slowdown),
            w2=float(self._runtime.score_w2_size),
            w3=float(self._runtime.score_w3_urgency),
            ablation_no_slowdown=bool(self._runtime.score_ablation_no_slowdown),
            ablation_no_size=bool(self._runtime.score_ablation_no_size),
            ablation_no_urgency=bool(self._runtime.score_ablation_no_urgency),
        )

    def _prioritize_heavy_tier_feasible(
        self, heavy_list: List[ScheduledRequest]
    ) -> List[ScheduledRequest]:
        """将当前 tier 占比下可 reserve 的请求置前，避免 WRR 把不可派请求永远顶在前面。"""
        ok: List[ScheduledRequest] = []
        blocked: List[ScheduledRequest] = []
        for r in heavy_list:
            bk = r.profile.size_bucket
            if self._budget.can_reserve_heavy(r.reserved_cost, bk):
                ok.append(r)
            else:
                blocked.append(r)
        return ok + blocked

    @staticmethod
    def _p95_int(vals: List[int]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        n = len(s)
        k = (n - 1) * 0.95
        lo = int(k)
        hi = min(lo + 1, n - 1)
        w = k - lo
        return float(s[lo] * (1 - w) + s[hi] * w)

    def _tiered_scheduler_metrics(self, now_ms: int) -> Dict[str, Any]:
        qlh = self._queues.queue_lengths_by_heavy_tier()
        ql = {**qlh, "short": self._queues.interactive_size()}
        ages: Dict[str, List[int]] = {"medium": [], "long": [], "xlong": []}
        for tier, qname in (
            ("medium", "heavy_medium"),
            ("long", "heavy_long"),
            ("xlong", "heavy_xlong"),
        ):
            q = getattr(self._queues, qname)
            for r in q:
                if r.status == "queued":
                    ages[tier].append(now_ms - r.enqueued_at_ms)
        age_p95 = {k: round(self._p95_int(v), 4) for k, v in ages.items()}
        sh = self._metrics.scheduler_heavy_dispatch_by_bucket
        tot = sum(sh.values()) or 1
        share = {
            k: round(float(sh.get(k, 0)) / tot, 6) for k in ("medium", "long", "xlong")
        }
        return {
            "queue_length_by_bucket": ql,
            "queue_age_p95_by_bucket": age_p95,
            "xlong_queue_age_p95_ms": age_p95.get("xlong"),
            "inflight_distribution_by_bucket": {
                "medium": self._budget.heavy_medium_current,
                "long": self._budget.heavy_long_current,
                "xlong": self._budget.heavy_xlong_current,
            },
            "scheduler_dispatch_count_by_bucket": {
                k: int(self._metrics.scheduler_heavy_dispatch_by_bucket.get(k, 0))
                for k in ("medium", "long", "xlong")
            },
            "scheduler_dispatch_share_by_bucket": share,
            "xlong_dispatch_share": share.get("xlong"),
            "urgency_score_distribution": dict(self._metrics.urgency_score_histogram),
            "age_based_promotions_count": self._metrics.age_based_promotions_total,
            "tier_config": {
                "tiered_heavy_enabled": self._runtime.tiered_heavy_enabled,
                "heavy_scheduler_mode": self._runtime.heavy_scheduler_mode,
                "heavy_wrr_medium": self._runtime.heavy_wrr_medium,
                "heavy_wrr_long": self._runtime.heavy_wrr_long,
                "heavy_wrr_xlong": self._runtime.heavy_wrr_xlong,
            },
        }

    def _apply_heavy_age_promotions(self, now_ms: int) -> None:
        thr1 = int(self._runtime.heavy_age_promote_ms_1)
        thr2 = int(self._runtime.heavy_age_promote_ms_2)
        for r in self._queues.heavy:
            if r.status != "queued":
                continue
            wait = now_ms - r.enqueued_at_ms
            if thr2 > 0 and wait > thr2:
                r.promoted = True
                r.release_at_ms = min(r.release_at_ms, now_ms)
            if thr1 > 0 and wait > thr1:
                r.release_at_ms = min(r.release_at_ms, now_ms)
                if not r.age_promotion_recorded:
                    r.age_promotion_recorded = True
                    self._metrics.age_based_promotions_total += 1

    def _completion_guarantee_metrics(self, now_ms: int) -> Dict[str, Any]:
        unfinished = sum(
            1
            for r in self._repo.all_values()
            if r.status in ("queued", "dispatched")
        )
        rate = float(self._metrics.completed_total) / float(
            max(1, self._submitted_total)
        )
        # Guard against rare double-accounting under async teardown; CR must stay a valid fraction.
        rate = max(0.0, min(1.0, rate))
        ts = self._tiered_scheduler_metrics(now_ms)
        return {
            "deadline_completion_enabled": self._runtime.deadline_completion_enabled,
            "deadline_aware_scheduling_enabled": self._runtime.deadline_aware_scheduling_enabled,
            "submitted_total": self._submitted_total,
            "deadline_override_count": self._metrics.deadline_override_dispatch_total,
            "deadline_violation_count": self._metrics.deadline_violation_total,
            "timeout_count_by_bucket": dict(self._metrics.timeout_count_by_bucket),
            "queue_age_p95_by_bucket": ts.get("queue_age_p95_by_bucket"),
            "completion_rate": round(rate, 6),
            "unfinished_request_count": unfinished,
        }

    async def _dispatch_capacity_partitioned(
        self,
        now: int,
        trigger: str,
        to_run: List[ScheduledRequest],
    ) -> None:
        ss = max(0.0, min(1.0, float(self._runtime.partition_short_share)))
        hs = 1.0 - ss
        self._partition_short_credits += ss
        self._partition_heavy_credits += hs

        while self._partition_short_credits >= 1.0:
            picked = self._pick_short_fifo(now)
            if picked is None:
                break
            self._partition_short_credits -= 1.0
            await self._do_dispatch(picked, now, trigger, to_run, "partition_short")

        while self._partition_heavy_credits >= 1.0:
            picked = self._pick_heavy_by_score(now)
            if picked is None:
                break
            self._partition_heavy_credits -= 1.0
            await self._do_dispatch(picked, now, trigger, to_run, "partition_heavy")

        if self._partition_short_credits >= 1.0 and self._partition_heavy_credits < 1.0:
            picked = self._pick_short_fifo(now)
            if picked is not None:
                self._partition_short_credits -= 1.0
                await self._do_dispatch(picked, now, trigger, to_run, "partition_short")
        if self._partition_heavy_credits >= 1.0 and self._partition_short_credits < 1.0:
            picked = self._pick_heavy_by_score(now)
            if picked is not None:
                self._partition_heavy_credits -= 1.0
                await self._do_dispatch(picked, now, trigger, to_run, "partition_heavy")

        self._partition_short_credits = min(self._partition_short_credits, 3.0)
        self._partition_heavy_credits = min(self._partition_heavy_credits, 3.0)

    def _pick_short_fifo(self, now: int) -> Optional[ScheduledRequest]:
        for r in self._queues.interactive:
            if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                if self._budget.try_reserve_interactive(r.reserved_cost):
                    removed = self._queues.remove_from_interactive(r.request_id)
                    if removed is None:
                        self._budget.release_interactive(r.reserved_cost)
                        continue
                    return removed
                else:
                    _bump_budget_wait(r, now)
                    self._metrics.short_budget_blocked_total += 1
        return None

    def _pick_heavy_by_score(self, now: int) -> Optional[ScheduledRequest]:
        candidates: List[ScheduledRequest] = []
        for r in self._queues.heavy:
            if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                candidates.append(r)
        if not candidates:
            return None
        heavy_costs = [c.predicted_cost for c in candidates]
        ref_cost = compute_reference_cost(
            heavy_costs, float(self._runtime.score_reference_cost_fallback)
        )
        scored = [(r, self._unified_score(r, now, ref_cost)) for r in candidates]
        scored.sort(key=lambda x: (-x[1], x[0].enqueued_at_ms))
        if self._runtime.partition_debug:
            _agent_dbg(
                "PARTITION",
                "engine._pick_heavy_by_score",
                "heavy_score_candidates",
                {
                    "candidates": [
                        {"rid": r.request_id, "bucket": r.profile.size_bucket, "score": round(s, 6)}
                        for r, s in scored[:15]
                    ],
                    "selected": scored[0][0].request_id if scored else None,
                },
            )
        for r, score in scored:
            bk = r.profile.size_bucket
            if not self._budget.try_reserve_heavy(r.reserved_cost, bk):
                _bump_budget_wait(r, now)
                self._metrics.heavy_budget_blocked_total += 1
                continue
            removed = self._queues.remove_from_heavy(r.request_id)
            if removed is None:
                self._budget.release_heavy(r.reserved_cost, bk)
                continue
            wait_ms = max(0, now - removed.enqueued_at_ms)
            pc = max(1, removed.predicted_cost)
            removed.dispatch_score = score
            removed.waiting_at_dispatch_ms = wait_ms
            removed.slowdown_at_dispatch = float(wait_ms + pc) / float(pc)
            removed.normalized_size_at_dispatch = float(pc) / max(1.0, ref_cost)
            if removed.deadline_at_ms > 0:
                slack = float(removed.deadline_at_ms - now - pc)
                removed.urgency_at_dispatch = max(0.0, -slack / float(pc))
            self._metrics.record_slowdown_sample(bk, removed.slowdown_at_dispatch)
            self._metrics.record_score_sample(bk, score)
            return removed
        return None

    def _sp_pick_short_fifo(self, now: int) -> Optional[ScheduledRequest]:
        """Pick first ready short request (FIFO) that passes budget."""
        for r in self._queues.interactive:
            if r.status != "queued" or r.release_at_ms > now or r.next_retry_at_ms > now:
                continue
            if not self._budget.try_reserve_interactive(r.reserved_cost):
                _bump_budget_wait(r, now)
                self._metrics.short_budget_blocked_total += 1
                continue
            removed = self._queues.remove_from_interactive(r.request_id)
            if removed is None:
                self._budget.release_interactive(r.reserved_cost)
                continue
            return removed
        return None

    def _sp_pick_heavy_feasible_argmax(self, now: int) -> Optional[ScheduledRequest]:
        """Pick highest-score heavy request from the feasible set (budget-passable)."""
        candidates: List[ScheduledRequest] = []
        for r in self._queues.heavy:
            if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                candidates.append(r)
        if not candidates:
            return None
        heavy_costs = [c.predicted_cost for c in candidates]
        ref_cost = compute_reference_cost(
            heavy_costs, float(self._runtime.score_reference_cost_fallback)
        )
        scored = [(r, self._unified_score(r, now, ref_cost)) for r in candidates]
        scored.sort(key=lambda x: (-x[1], x[0].enqueued_at_ms))

        feasible: List[Tuple[ScheduledRequest, float]] = []
        for r, score in scored:
            bk = r.profile.size_bucket
            if self._budget.can_reserve_heavy(r.reserved_cost, bk):
                feasible.append((r, score))

        if not feasible:
            for r, _ in scored:
                _bump_budget_wait(r, now)
                self._metrics.heavy_budget_blocked_total += 1
            return None

        top_r, top_score = feasible[0]
        bk = top_r.profile.size_bucket
        if not self._budget.try_reserve_heavy(top_r.reserved_cost, bk):
            return None
        removed = self._queues.remove_from_heavy(top_r.request_id)
        if removed is None:
            self._budget.release_heavy(top_r.reserved_cost, bk)
            return None

        wait_ms = max(0, now - removed.enqueued_at_ms)
        pc = max(1, removed.predicted_cost)
        removed.dispatch_score = top_score
        removed.waiting_at_dispatch_ms = wait_ms
        removed.slowdown_at_dispatch = float(wait_ms + pc) / float(pc)
        removed.normalized_size_at_dispatch = float(pc) / max(1.0, ref_cost)
        if removed.deadline_at_ms > 0:
            slack = float(removed.deadline_at_ms - now - pc)
            removed.urgency_at_dispatch = max(0.0, -slack / float(pc))
        self._metrics.record_slowdown_sample(bk, removed.slowdown_at_dispatch)
        self._metrics.record_score_sample(bk, top_score)
        self._metrics.record_sp_feasible_pick(0, len(feasible))
        return removed

    def _sp_maybe_reset_window(self) -> None:
        ws = max(2, int(self._runtime.sp_window_size))
        if self._sp_wnd_dispatched >= ws:
            self._metrics.record_sp_window(
                self._sp_wnd_short_remaining_start - self._sp_wnd_short_remaining,
                self._sp_wnd_heavy_remaining_start - self._sp_wnd_heavy_remaining,
                self._sp_wnd_short_remaining_start,
                self._sp_wnd_heavy_remaining_start,
                self._sp_wnd_borrowed,
            )
            ss = max(0.01, min(0.99, float(self._runtime.partition_short_share)))
            short_cap = max(1, round(ws * ss))
            heavy_cap = ws - short_cap
            self._sp_wnd_short_remaining = short_cap
            self._sp_wnd_heavy_remaining = heavy_cap
            self._sp_wnd_short_remaining_start = short_cap
            self._sp_wnd_heavy_remaining_start = heavy_cap
            self._sp_wnd_dispatched = 0
            self._sp_wnd_borrowed = 0

    async def _dispatch_strict_slot_partitioned(
        self,
        now: int,
        trigger: str,
        to_run: List[ScheduledRequest],
    ) -> None:
        ws = max(2, int(self._runtime.sp_window_size))
        if self._sp_wnd_dispatched == 0 and self._sp_wnd_short_remaining == 0 and self._sp_wnd_heavy_remaining == 0:
            ss = max(0.01, min(0.99, float(self._runtime.partition_short_share)))
            short_cap = max(1, round(ws * ss))
            heavy_cap = ws - short_cap
            self._sp_wnd_short_remaining = short_cap
            self._sp_wnd_heavy_remaining = heavy_cap
            self._sp_wnd_short_remaining_start = short_cap
            self._sp_wnd_heavy_remaining_start = heavy_cap

        short_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.interactive
        )
        heavy_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.heavy
        )

        dispatched_any = True
        while dispatched_any:
            dispatched_any = False

            if self._sp_wnd_short_remaining > 0 and short_has:
                picked = self._sp_pick_short_fifo(now)
                if picked is not None:
                    self._sp_wnd_short_remaining -= 1
                    self._sp_wnd_dispatched += 1
                    self._metrics.record_sp_dispatch("short", picked.profile.size_bucket, False, now)
                    await self._do_dispatch(picked, now, trigger, to_run, "sp_short")
                    dispatched_any = True
                    self._sp_maybe_reset_window()
                    short_has = any(
                        r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
                        for r in self._queues.interactive
                    )
                    continue

            if self._sp_wnd_heavy_remaining > 0 and heavy_has:
                picked = self._sp_pick_heavy_feasible_argmax(now)
                if picked is not None:
                    self._sp_wnd_heavy_remaining -= 1
                    self._sp_wnd_dispatched += 1
                    self._metrics.record_sp_dispatch("heavy", picked.profile.size_bucket, False, now)
                    await self._do_dispatch(picked, now, trigger, to_run, "sp_heavy")
                    dispatched_any = True
                    self._sp_maybe_reset_window()
                    heavy_has = any(
                        r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
                        for r in self._queues.heavy
                    )
                    continue

            if self._sp_wnd_short_remaining > 0 and not short_has and heavy_has:
                picked = self._sp_pick_heavy_feasible_argmax(now)
                if picked is not None:
                    self._sp_wnd_short_remaining -= 1
                    self._sp_wnd_dispatched += 1
                    self._sp_wnd_borrowed += 1
                    self._metrics.record_sp_dispatch("heavy_borrow", picked.profile.size_bucket, True, now)
                    await self._do_dispatch(picked, now, trigger, to_run, "sp_heavy_borrow")
                    dispatched_any = True
                    self._sp_maybe_reset_window()
                    heavy_has = any(
                        r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
                        for r in self._queues.heavy
                    )
                    continue

            if self._sp_wnd_heavy_remaining > 0 and not heavy_has and short_has:
                picked = self._sp_pick_short_fifo(now)
                if picked is not None:
                    self._sp_wnd_heavy_remaining -= 1
                    self._sp_wnd_dispatched += 1
                    self._sp_wnd_borrowed += 1
                    self._metrics.record_sp_dispatch("short_borrow", picked.profile.size_bucket, True, now)
                    await self._do_dispatch(picked, now, trigger, to_run, "sp_short_borrow")
                    dispatched_any = True
                    self._sp_maybe_reset_window()
                    short_has = any(
                        r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
                        for r in self._queues.interactive
                    )
                    continue

            break

    def _drr_pick_short(self, now: int) -> Optional[Tuple[ScheduledRequest, int]]:
        """DRR short pick: FIFO, returns (request, predicted_cost) or None."""
        for r in self._queues.interactive:
            if r.status != "queued" or r.release_at_ms > now or r.next_retry_at_ms > now:
                continue
            cost = max(1, r.predicted_cost)
            if not self._budget.try_reserve_interactive(r.reserved_cost):
                _bump_budget_wait(r, now)
                self._metrics.short_budget_blocked_total += 1
                continue
            removed = self._queues.remove_from_interactive(r.request_id)
            if removed is None:
                self._budget.release_interactive(r.reserved_cost)
                continue
            return (removed, cost)
        return None

    def _drr_pick_heavy_feasible(self, now: int) -> Optional[Tuple[ScheduledRequest, int]]:
        """DRR heavy pick: feasible-set strict argmax by unified score."""
        candidates: List[ScheduledRequest] = []
        for r in self._queues.heavy:
            if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                candidates.append(r)
        if not candidates:
            return None
        heavy_costs = [c.predicted_cost for c in candidates]
        ref_cost = compute_reference_cost(
            heavy_costs, float(self._runtime.score_reference_cost_fallback)
        )
        scored = [(r, self._unified_score(r, now, ref_cost)) for r in candidates]
        scored.sort(key=lambda x: (-x[1], x[0].enqueued_at_ms))

        feasible: List[Tuple[ScheduledRequest, float]] = []
        for r, score in scored:
            bk = r.profile.size_bucket
            if self._budget.can_reserve_heavy(r.reserved_cost, bk):
                feasible.append((r, score))
        if not feasible:
            for r, _ in scored:
                _bump_budget_wait(r, now)
                self._metrics.heavy_budget_blocked_total += 1
            return None

        top_r, top_score = feasible[0]
        bk = top_r.profile.size_bucket
        if not self._budget.try_reserve_heavy(top_r.reserved_cost, bk):
            return None
        removed = self._queues.remove_from_heavy(top_r.request_id)
        if removed is None:
            self._budget.release_heavy(top_r.reserved_cost, bk)
            return None

        wait_ms = max(0, now - removed.enqueued_at_ms)
        pc = max(1, removed.predicted_cost)
        removed.dispatch_score = top_score
        removed.waiting_at_dispatch_ms = wait_ms
        removed.slowdown_at_dispatch = float(wait_ms + pc) / float(pc)
        removed.normalized_size_at_dispatch = float(pc) / max(1.0, ref_cost)
        if removed.deadline_at_ms > 0:
            slack = float(removed.deadline_at_ms - now - pc)
            removed.urgency_at_dispatch = max(0.0, -slack / float(pc))
        self._metrics.record_slowdown_sample(bk, removed.slowdown_at_dispatch)
        self._metrics.record_score_sample(bk, top_score)
        self._metrics.record_drr_feasible_pick(0, len(feasible))
        return (removed, pc)

    async def _dispatch_drr_fair(
        self,
        now: int,
        trigger: str,
        to_run: List[ScheduledRequest],
    ) -> None:
        ss = max(0.01, min(0.99, float(self._runtime.partition_short_share)))
        hs = 1.0 - ss
        q = max(1, int(self._runtime.drr_quantum))
        short_quantum = ss * q
        heavy_quantum = hs * q

        self._drr_short_deficit += short_quantum
        self._drr_heavy_deficit += heavy_quantum

        self._metrics.record_drr_deficit(now, self._drr_short_deficit, self._drr_heavy_deficit)

        dispatched_any = False
        short_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.interactive
        )
        heavy_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.heavy
        )
        had_work_at_start = short_has or heavy_has

        while True:
            did = False

            if short_has and self._drr_short_deficit > 0:
                result = self._drr_pick_short(now)
                if result is not None:
                    picked, cost = result
                    self._drr_short_deficit -= cost
                    self._metrics.record_drr_dispatch("short", picked.profile.size_bucket, cost, now, False)
                    await self._do_dispatch(picked, now, trigger, to_run, "drr_short")
                    dispatched_any = True
                    did = True
                    short_has = any(
                        r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
                        for r in self._queues.interactive
                    )

            if heavy_has and self._drr_heavy_deficit > 0:
                result = self._drr_pick_heavy_feasible(now)
                if result is not None:
                    picked, cost = result
                    self._drr_heavy_deficit -= cost
                    self._metrics.record_drr_dispatch("heavy", picked.profile.size_bucket, cost, now, False)
                    await self._do_dispatch(picked, now, trigger, to_run, "drr_heavy")
                    dispatched_any = True
                    did = True
                    heavy_has = any(
                        r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
                        for r in self._queues.heavy
                    )

            if not did:
                break

        short_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.interactive
        )
        heavy_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.heavy
        )

        if not short_has and heavy_has and self._drr_short_deficit > 0:
            self._drr_heavy_deficit += self._drr_short_deficit
            self._drr_short_deficit = 0.0
            while self._drr_heavy_deficit > 0:
                result = self._drr_pick_heavy_feasible(now)
                if result is None:
                    break
                picked, cost = result
                self._drr_heavy_deficit -= cost
                self._metrics.record_drr_dispatch("heavy_wc", picked.profile.size_bucket, cost, now, True)
                await self._do_dispatch(picked, now, trigger, to_run, "drr_heavy_wc")
                dispatched_any = True

        if not heavy_has and short_has and self._drr_heavy_deficit > 0:
            self._drr_short_deficit += self._drr_heavy_deficit
            self._drr_heavy_deficit = 0.0
            while self._drr_short_deficit > 0:
                result = self._drr_pick_short(now)
                if result is None:
                    break
                picked, cost = result
                self._drr_short_deficit -= cost
                self._metrics.record_drr_dispatch("short_wc", picked.profile.size_bucket, cost, now, True)
                await self._do_dispatch(picked, now, trigger, to_run, "drr_short_wc")
                dispatched_any = True

        max_deficit_cap = q * 5.0
        self._drr_short_deficit = max(-max_deficit_cap, min(self._drr_short_deficit, max_deficit_cap))
        self._drr_heavy_deficit = max(-max_deficit_cap, min(self._drr_heavy_deficit, max_deficit_cap))

        self._metrics.record_drr_round(idle=had_work_at_start and not dispatched_any)

    async def _dispatch_adaptive_drr(
        self,
        now: int,
        trigger: str,
        to_run: List[ScheduledRequest],
    ) -> None:
        inflight = self._budget.interactive_current + self._budget.heavy_current
        threshold = max(1, int(self._runtime.mock.threshold_tokens))
        load = float(inflight) / float(threshold)

        base_share = max(0.01, min(0.99, float(self._runtime.partition_short_share)))
        delta = float(self._runtime.adrr_share_delta)
        low_thr = float(self._runtime.adrr_load_low)
        high_thr = float(self._runtime.adrr_load_high)

        if load < low_thr:
            level = "low"
            eff = min(0.99, base_share + delta)
        elif load > high_thr:
            level = "high"
            eff = max(0.01, base_share - delta)
        else:
            level = "medium"
            eff = base_share

        self._metrics.record_adrr_state(now, level, eff, load)

        saved = self._runtime.partition_short_share
        self._runtime.partition_short_share = eff
        await self._dispatch_drr_fair(now, trigger, to_run)
        self._runtime.partition_short_share = saved

    def _tc_pick_short(self, now: int) -> Optional[Tuple[ScheduledRequest, int]]:
        """Token-credit gated short FIFO pick. Returns (request, cost) or None."""
        for r in self._queues.interactive:
            if r.status != "queued" or r.release_at_ms > now or r.next_retry_at_ms > now:
                continue
            cost = max(1, r.predicted_cost)
            if self._tc_short_credit < cost:
                return None
            if not self._budget.try_reserve_interactive(r.reserved_cost):
                _bump_budget_wait(r, now)
                self._metrics.short_budget_blocked_total += 1
                continue
            removed = self._queues.remove_from_interactive(r.request_id)
            if removed is None:
                self._budget.release_interactive(r.reserved_cost)
                continue
            return (removed, cost)
        return None

    def _tc_pick_heavy(self, now: int) -> Optional[Tuple[ScheduledRequest, int]]:
        """Token-credit gated heavy pick by unified score. Returns (request, cost) or None."""
        candidates: List[ScheduledRequest] = []
        for r in self._queues.heavy:
            if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                candidates.append(r)
        if not candidates:
            return None
        heavy_costs = [c.predicted_cost for c in candidates]
        ref_cost = compute_reference_cost(
            heavy_costs, float(self._runtime.score_reference_cost_fallback)
        )
        scored = [(r, self._unified_score(r, now, ref_cost)) for r in candidates]
        scored.sort(key=lambda x: (-x[1], x[0].enqueued_at_ms))
        overall_top_rid = scored[0][0].request_id
        for r, score in scored:
            cost = max(1, r.predicted_cost)
            if self._tc_heavy_credit < cost:
                continue
            bk = r.profile.size_bucket
            if not self._budget.try_reserve_heavy(r.reserved_cost, bk):
                _bump_budget_wait(r, now)
                self._metrics.heavy_budget_blocked_total += 1
                continue
            removed = self._queues.remove_from_heavy(r.request_id)
            if removed is None:
                self._budget.release_heavy(r.reserved_cost, bk)
                continue
            wait_ms = max(0, now - removed.enqueued_at_ms)
            pc = max(1, removed.predicted_cost)
            removed.dispatch_score = score
            removed.waiting_at_dispatch_ms = wait_ms
            removed.slowdown_at_dispatch = float(wait_ms + pc) / float(pc)
            removed.normalized_size_at_dispatch = float(pc) / max(1.0, ref_cost)
            if removed.deadline_at_ms > 0:
                slack = float(removed.deadline_at_ms - now - pc)
                removed.urgency_at_dispatch = max(0.0, -slack / float(pc))
            self._metrics.record_slowdown_sample(bk, removed.slowdown_at_dispatch)
            self._metrics.record_score_sample(bk, score)
            self._metrics.tc_heavy_total_picks += 1
            if removed.request_id != overall_top_rid:
                self._metrics.tc_heavy_ordering_violations += 1
            return (removed, cost)
        return None

    async def _dispatch_true_capacity_partitioned(
        self,
        now: int,
        trigger: str,
        to_run: List[ScheduledRequest],
    ) -> None:
        ss = max(0.01, min(0.99, float(self._runtime.partition_short_share)))
        hs = 1.0 - ss
        q = max(1, int(self._runtime.tc_quantum))

        short_cap = max(500.0, ss * q * 5)
        heavy_cap = max(5000.0, hs * q * 5)
        self._tc_short_credit = min(self._tc_short_credit + ss * q, short_cap)
        self._tc_heavy_credit = min(self._tc_heavy_credit + hs * q, heavy_cap)

        self._metrics.record_tc_credit(now, self._tc_short_credit, self._tc_heavy_credit)

        while True:
            result = self._tc_pick_short(now)
            if result is None:
                break
            picked, cost = result
            self._tc_short_credit -= cost
            self._metrics.record_tc_dispatch("short", picked.profile.size_bucket, cost, now)
            await self._do_dispatch(picked, now, trigger, to_run, "tc_short")

        while True:
            result = self._tc_pick_heavy(now)
            if result is None:
                break
            picked, cost = result
            self._tc_heavy_credit -= cost
            self._metrics.record_tc_dispatch("heavy", picked.profile.size_bucket, cost, now)
            await self._do_dispatch(picked, now, trigger, to_run, "tc_heavy")

        short_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.interactive
        )
        heavy_has = any(
            r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now
            for r in self._queues.heavy
        )

        if not short_has and heavy_has and self._tc_short_credit > 0:
            self._tc_heavy_credit += self._tc_short_credit
            self._tc_short_credit = 0.0
            while True:
                result = self._tc_pick_heavy(now)
                if result is None:
                    break
                picked, cost = result
                self._tc_heavy_credit -= cost
                self._metrics.record_tc_dispatch("heavy_wc", picked.profile.size_bucket, cost, now)
                await self._do_dispatch(picked, now, trigger, to_run, "tc_heavy_wc")

        if not heavy_has and short_has and self._tc_heavy_credit > 0:
            self._tc_short_credit += self._tc_heavy_credit
            self._tc_heavy_credit = 0.0
            while True:
                result = self._tc_pick_short(now)
                if result is None:
                    break
                picked, cost = result
                self._tc_short_credit -= cost
                self._metrics.record_tc_dispatch("short_wc", picked.profile.size_bucket, cost, now)
                await self._do_dispatch(picked, now, trigger, to_run, "tc_short_wc")

    def _tc_metrics_overlay(self, snap: Dict[str, Any]) -> None:
        if self._dispatch_mode in ("drr_fair", "adaptive_drr"):
            drr = snap.get("drr_fair", {})
            drr["configured_short_share"] = round(float(self._runtime.partition_short_share), 6)
            drr["configured_heavy_share"] = round(1.0 - float(self._runtime.partition_short_share), 6)
            drr["drr_quantum"] = int(self._runtime.drr_quantum)
            drr["short_deficit_current"] = round(self._drr_short_deficit, 2)
            drr["heavy_deficit_current"] = round(self._drr_heavy_deficit, 2)
            snap["drr_fair"] = drr
        if self._dispatch_mode == "adaptive_drr":
            adrr = snap.get("adaptive_drr", {})
            adrr["base_short_share"] = round(float(self._runtime.partition_short_share), 6)
            adrr["adrr_load_low"] = float(self._runtime.adrr_load_low)
            adrr["adrr_load_high"] = float(self._runtime.adrr_load_high)
            adrr["adrr_share_delta"] = float(self._runtime.adrr_share_delta)
            snap["adaptive_drr"] = adrr
        if self._overload.cfg.enabled:
            snap["overload_controller"] = self._overload.metrics_snapshot()
            snap["overload_controller"]["reject_total"] = self._olc_reject_total
            snap["overload_controller"]["defer_total"] = self._olc_defer_total
        if self._dispatch_mode == "true_capacity_partitioned":
            tc = snap.get("true_capacity", {})
            tc["configured_short_share"] = round(float(self._runtime.partition_short_share), 6)
            tc["configured_heavy_share"] = round(1.0 - float(self._runtime.partition_short_share), 6)
            tc["tc_quantum"] = int(self._runtime.tc_quantum)
            tc["short_credit_current"] = round(self._tc_short_credit, 2)
            tc["heavy_credit_current"] = round(self._tc_heavy_credit, 2)
            snap["true_capacity"] = tc
        if self._dispatch_mode == "strict_slot_partitioned":
            sp = snap.get("strict_partition", {})
            sp["configured_short_slot_share"] = round(float(self._runtime.partition_short_share), 6)
            sp["configured_heavy_slot_share"] = round(1.0 - float(self._runtime.partition_short_share), 6)
            sp["sp_window_size"] = int(self._runtime.sp_window_size)
            snap["strict_partition"] = sp

    async def _do_dispatch(
        self,
        removed: ScheduledRequest,
        now: int,
        trigger: str,
        to_run: List[ScheduledRequest],
        source: str,
    ) -> None:
        bk = removed.profile.size_bucket
        removed.status = "dispatched"
        removed.dispatch_trigger_source = source
        to_run.append(removed)
        self._metrics.record_dispatch_path(
            path_type=removed.path_type or "scheduler",
            trigger=trigger,
            size_bucket=bk,
            entered_queue=removed.entered_queue,
        )
        self._metrics.record_partition_dispatch(bk)
        self._events.append(
            "dispatched",
            removed.request_id,
            detail=await self._full_dispatch_detail(removed, now, trigger),
        )
        self._metrics.dispatched_total += 1

    def _build_overload_signals(self) -> OverloadSignals:
        inflight = self._budget.interactive_current + self._budget.heavy_current
        threshold = max(1, int(self._runtime.mock.threshold_tokens))
        load = float(inflight) / float(threshold)
        ages: List[int] = []
        now = self._now_ms()
        for r in self._queues.heavy:
            if r.status == "queued":
                ages.append(now - r.enqueued_at_ms)
        ages_sorted = sorted(ages)
        age_p95 = 0.0
        if ages_sorted:
            n = len(ages_sorted)
            k = (n - 1) * 0.95
            lo = int(k)
            hi = min(lo + 1, n - 1)
            w = k - lo
            age_p95 = float(ages_sorted[lo]) * (1 - w) + float(ages_sorted[hi]) * w
        lat = sorted(self._olc_recent_latencies[-100:]) if self._olc_recent_latencies else []
        gp95 = 0.0
        if lat:
            n = len(lat)
            k = (n - 1) * 0.95
            lo = int(k)
            hi = min(lo + 1, n - 1)
            w = k - lo
            gp95 = float(lat[lo]) * (1 - w) + float(lat[hi]) * w
        return OverloadSignals(
            provider_load=load,
            heavy_queue_len=self._queues.heavy_size(),
            heavy_queue_age_p95_ms=age_p95,
            recent_global_p95_ms=gp95,
        )

    def _record_completion_latency(self, latency_ms: float) -> None:
        self._olc_recent_latencies.append(latency_ms)
        if len(self._olc_recent_latencies) > 200:
            self._olc_recent_latencies = self._olc_recent_latencies[-100:]

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def apply_config(self, body: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(body)
        if "deadline_completion" in d and isinstance(d["deadline_completion"], dict):
            dc = d.pop("deadline_completion")
            for k, v in dc.items():
                if not hasattr(self._runtime, k):
                    continue
                if k in (
                    "deadline_short_ms",
                    "deadline_medium_ms",
                    "deadline_long_ms",
                    "deadline_xlong_ms_min",
                    "deadline_xlong_ms_max",
                    "deadline_safety_margin_ms",
                    "xlong_dispatch_every_k",
                ):
                    setattr(self._runtime, k, int(v))
                elif k in ("xlong_min_dispatch_ratio",):
                    setattr(self._runtime, k, float(v))
                elif k in ("deadline_completion_enabled", "deadline_aware_scheduling_enabled"):
                    setattr(self._runtime, k, bool(v))
        if "tiered_heavy_scheduler" in d and isinstance(d["tiered_heavy_scheduler"], dict):
            th = d.pop("tiered_heavy_scheduler")
            for k, v in th.items():
                if not hasattr(self._runtime, k):
                    continue
                if k in (
                    "heavy_age_promote_ms_1",
                    "heavy_age_promote_ms_2",
                    "heavy_burst_dispatch_per_round",
                ):
                    setattr(self._runtime, k, int(v))
                elif k in (
                    "heavy_wrr_medium",
                    "heavy_wrr_long",
                    "heavy_wrr_xlong",
                    "heavy_max_inflight_share_xlong",
                    "heavy_max_inflight_share_long",
                    "heavy_min_inflight_share_medium",
                    "heavy_base_priority_medium",
                    "heavy_base_priority_long",
                    "heavy_base_priority_xlong",
                    "heavy_aging_priority_weight",
                    "heavy_urgency_slack_weight",
                ):
                    setattr(self._runtime, k, float(v))
                elif k == "tiered_heavy_enabled":
                    setattr(self._runtime, k, bool(v))
                elif k == "heavy_estimated_service_use_p90":
                    setattr(self._runtime, k, bool(v))
                elif k == "heavy_scheduler_mode":
                    setattr(self._runtime, k, str(v))
        if "structure_ablation_mode" in d:
            raw = d.pop("structure_ablation_mode")
            self._structure_ablation_mode = (
                None if raw in (None, "", "none") else str(raw)
            )
        if "dispatch_mode" in d:
            raw = d.pop("dispatch_mode")
            self._dispatch_mode = "default" if raw in (None, "", "none") else str(raw)
        if "hybrid_short_load_max" in d:
            self._hybrid_short_load_max = float(d.pop("hybrid_short_load_max"))
        if "provider_aware_adaptive" in d:
            self._use_provider_adaptive = bool(d.pop("provider_aware_adaptive"))
        if "quota_short_bypass" in d and isinstance(d["quota_short_bypass"], dict):
            q = d.pop("quota_short_bypass")
            if "direct_short_load_threshold" in q:
                self._quota_direct_short_load_threshold = float(
                    q["direct_short_load_threshold"]
                )
            if "max_direct_short_inflight" in q:
                raw_m = q["max_direct_short_inflight"]
                if isinstance(raw_m, str) and str(raw_m).lower() == "unlimited":
                    self._quota_max_direct_short_inflight = -1
                else:
                    self._quota_max_direct_short_inflight = int(raw_m)
            if "heavy_floor_after_k_short" in q:
                self._quota_heavy_floor_after_k = int(q["heavy_floor_after_k_short"])
            if "heavy_floor_max_wait_ms" in q:
                self._quota_heavy_floor_max_wait_ms = int(q["heavy_floor_max_wait_ms"])
            if "heavy_floor_silence_ms" in q:
                self._quota_heavy_floor_silence_ms = int(q["heavy_floor_silence_ms"])
        if "adaptive_scheduler_enabled" in d:
            self._adaptive_enabled = bool(d.pop("adaptive_scheduler_enabled"))
        if "adaptive" in d and isinstance(d["adaptive"], dict):
            self._congestion_ctrl.configure_from_dict(d.pop("adaptive"))
        if "interactive_max_tokens" in d:
            self._budget.set_interactive_max(d.pop("interactive_max_tokens"))
        if "heavy_max_tokens" in d:
            self._budget.set_heavy_max(d.pop("heavy_max_tokens"))
        if "max_inflight_tokens" in d:
            tot = d.pop("max_inflight_tokens")
            if tot in ("unlimited", -1) or (
                isinstance(tot, str) and str(tot).lower() == "unlimited"
            ):
                self._budget.set_interactive_max("unlimited")
                self._budget.set_heavy_max("unlimited")
            else:
                t = int(tot)
                i_part = max(1, int(t * 0.3))
                h_part = max(1, t - i_part)
                self._budget.set_interactive_max(i_part)
                self._budget.set_heavy_max(h_part)
        if "unified_scorer" in d and isinstance(d["unified_scorer"], dict):
            us = d.pop("unified_scorer")
            for k, v in us.items():
                if not hasattr(self._runtime, k):
                    continue
                if k.startswith("score_w") or k == "score_reference_cost_fallback":
                    setattr(self._runtime, k, float(v))
                elif k.startswith("score_ablation") or k in ("unified_score_debug", "partition_debug"):
                    setattr(self._runtime, k, bool(v))
                elif k == "partition_short_share":
                    setattr(self._runtime, k, float(v))
                elif k in ("tc_quantum", "sp_window_size", "drr_quantum"):
                    setattr(self._runtime, k, int(v))
                elif k in ("adrr_load_low", "adrr_load_high", "adrr_share_delta"):
                    setattr(self._runtime, k, float(v))
        if "overload_controller" in d and isinstance(d["overload_controller"], dict):
            self._overload.configure(d.pop("overload_controller"))
        self._runtime.merge(d)
        self._sync_heavy_tier_caps()
        if self._structure_ablation_mode in ("naive_with_framework", "fastpath_only"):
            self._apply_minimal_framework_overrides()
        out = {
            "ok": True,
            "interactive_max_tokens": self._budget.interactive_max,
            "heavy_max_tokens": self._budget.heavy_max,
            "structure_ablation_mode": self._structure_ablation_mode,
            "dispatch_mode": self._dispatch_mode,
            "hybrid_short_load_max": self._hybrid_short_load_max,
            "provider_aware_adaptive": self._use_provider_adaptive,
            "adaptive_scheduler_enabled": self._adaptive_enabled,
            "quota_short_bypass": {
                "direct_short_load_threshold": self._quota_direct_short_load_threshold,
                "max_direct_short_inflight": self._quota_max_direct_short_inflight,
                "heavy_floor_after_k_short": self._quota_heavy_floor_after_k,
                "heavy_floor_max_wait_ms": self._quota_heavy_floor_max_wait_ms,
                "heavy_floor_silence_ms": self._quota_heavy_floor_silence_ms,
            },
            "tiered_heavy_scheduler": {
                "tiered_heavy_enabled": self._runtime.tiered_heavy_enabled,
                "heavy_scheduler_mode": self._runtime.heavy_scheduler_mode,
                "heavy_wrr_medium": self._runtime.heavy_wrr_medium,
                "heavy_wrr_long": self._runtime.heavy_wrr_long,
                "heavy_wrr_xlong": self._runtime.heavy_wrr_xlong,
                "heavy_max_inflight_share_xlong": self._runtime.heavy_max_inflight_share_xlong,
                "heavy_max_inflight_share_long": self._runtime.heavy_max_inflight_share_long,
                "heavy_min_inflight_share_medium": self._runtime.heavy_min_inflight_share_medium,
                "heavy_age_promote_ms_1": self._runtime.heavy_age_promote_ms_1,
                "heavy_age_promote_ms_2": self._runtime.heavy_age_promote_ms_2,
                "heavy_burst_dispatch_per_round": self._runtime.heavy_burst_dispatch_per_round,
                "heavy_base_priority_medium": self._runtime.heavy_base_priority_medium,
                "heavy_base_priority_long": self._runtime.heavy_base_priority_long,
                "heavy_base_priority_xlong": self._runtime.heavy_base_priority_xlong,
                "heavy_aging_priority_weight": self._runtime.heavy_aging_priority_weight,
                "heavy_urgency_slack_weight": self._runtime.heavy_urgency_slack_weight,
                "heavy_estimated_service_use_p90": self._runtime.heavy_estimated_service_use_p90,
            },
            "deadline_completion": {
                "deadline_completion_enabled": self._runtime.deadline_completion_enabled,
                "deadline_aware_scheduling_enabled": self._runtime.deadline_aware_scheduling_enabled,
                "deadline_short_ms": self._runtime.deadline_short_ms,
                "deadline_medium_ms": self._runtime.deadline_medium_ms,
                "deadline_long_ms": self._runtime.deadline_long_ms,
                "deadline_xlong_ms_min": self._runtime.deadline_xlong_ms_min,
                "deadline_xlong_ms_max": self._runtime.deadline_xlong_ms_max,
                "deadline_safety_margin_ms": self._runtime.deadline_safety_margin_ms,
                "xlong_dispatch_every_k": self._runtime.xlong_dispatch_every_k,
                "xlong_min_dispatch_ratio": self._runtime.xlong_min_dispatch_ratio,
            },
            "unified_scorer": {
                "score_w1_slowdown": self._runtime.score_w1_slowdown,
                "score_w2_size": self._runtime.score_w2_size,
                "score_w3_urgency": self._runtime.score_w3_urgency,
                "score_reference_cost_fallback": self._runtime.score_reference_cost_fallback,
                "score_ablation_no_slowdown": self._runtime.score_ablation_no_slowdown,
                "score_ablation_no_size": self._runtime.score_ablation_no_size,
                "score_ablation_no_urgency": self._runtime.score_ablation_no_urgency,
                "unified_score_debug": self._runtime.unified_score_debug,
                "partition_short_share": self._runtime.partition_short_share,
                "partition_debug": self._runtime.partition_debug,
                "tc_quantum": self._runtime.tc_quantum,
                "sp_window_size": self._runtime.sp_window_size,
                "drr_quantum": self._runtime.drr_quantum,
            },
            "runtime": {
                "prior_mode": self._runtime.prior_mode,
                "prediction_noise_level": self._runtime.prediction_noise_level,
                "starvation_ms": self._runtime.starvation_ms,
                "heavy_reject_backoff_ms": self._runtime.heavy_reject_backoff_ms,
                "micro_delay_short_ms": self._runtime.micro_delay_short_ms,
                "micro_delay_medium_ms": self._runtime.micro_delay_medium_ms,
                "micro_delay_long_ms": self._runtime.micro_delay_long_ms,
                "micro_delay_xlong_ms": self._runtime.micro_delay_xlong_ms,
                "mock": {
                    "base_per_token_ms": self._runtime.mock.base_per_token_ms,
                    "congestion_alpha": self._runtime.mock.congestion_alpha,
                    "threshold_tokens": self._runtime.mock.threshold_tokens,
                    "threshold_requests": self._runtime.mock.threshold_requests,
                    "congestion_alpha_requests": self._runtime.mock.congestion_alpha_requests,
                    "jitter_ms": self._runtime.mock.jitter_ms,
                    "diag_seed": self._runtime.mock.diag_seed,
                },
            },
        }
        # region agent log
        _agent_dbg(
            "H5",
            "engine.apply_config",
            "effective_config",
            {
                "dispatch_mode": self._dispatch_mode,
                "provider_aware_adaptive": self._use_provider_adaptive,
                "adaptive_scheduler_enabled": self._adaptive_enabled,
            },
        )
        # endregion
        return out

    def _apply_minimal_framework_overrides(self) -> None:
        """结构消融：无预算/无 delay/backoff，关闭 adaptive。"""
        self._adaptive_enabled = False
        self._budget.set_interactive_max("unlimited")
        self._budget.set_heavy_max("unlimited")
        self._runtime.micro_delay_short_ms = 0
        self._runtime.micro_delay_medium_ms = 0
        self._runtime.micro_delay_long_ms = 0
        self._runtime.micro_delay_xlong_ms = 0
        self._runtime.heavy_reject_backoff_ms = 0

    def get_mock_diagnostics(self) -> Dict[str, Any]:
        return self._provider.get_diagnostics_export()

    async def reset(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self._queues = DualQueues()
        self._repo.clear()
        self._events.clear()
        self._metrics.reset()
        self._budget.reset_usage()
        self._congestion.reset()
        self._provider.clear_diagnostics()
        self._congestion_ctrl.reset()
        self._adaptive_enabled = False
        self._structure_ablation_mode = None
        self._dispatch_mode = "default"
        self._hybrid_short_load_max = 0.85
        self._use_provider_adaptive = False
        self._runtime = SchedulerRuntimeParams()
        self._provider.set_runtime(self._runtime)
        self._budget.set_interactive_max(self._settings.interactive_inflight_tokens)
        self._budget.set_heavy_max(self._settings.heavy_inflight_tokens)
        self._direct_short_inflight = 0
        self._direct_short_inflight_peak = 0
        self._consecutive_direct_short = 0
        self._last_scheduler_dispatch_ms = 0
        self._scheduler_path_dispatch_total = 0
        self._heavy_floor_trigger_total = 0
        self._heavy_floor_reason_counts = defaultdict(int)
        self._quota_direct_short_load_threshold = 0.8
        self._quota_max_direct_short_inflight = 4
        self._quota_heavy_floor_after_k = 4
        self._quota_heavy_floor_max_wait_ms = 500
        self._quota_heavy_floor_silence_ms = 100
        self._oldest_scheduler_age_samples = []
        self._submitted_total = 0
        self._heavy_non_xlong_streak = 0
        self._partition_short_credits = 0.0
        self._partition_heavy_credits = 0.0
        self._tc_short_credit = 0.0
        self._tc_heavy_credit = 0.0
        self._sp_wnd_short_remaining = 0
        self._sp_wnd_heavy_remaining = 0
        self._sp_wnd_dispatched = 0
        self._sp_wnd_borrowed = 0
        self._drr_short_deficit = 0.0
        self._drr_heavy_deficit = 0.0
        self._overload.reset()
        self._olc_deferred = []
        self._olc_reject_total = 0
        self._olc_defer_total = 0
        self._olc_recent_latencies = []
        self._sync_heavy_tier_caps()

    def _apply_adaptive_runtime_params(self, p: AdaptiveModeParams) -> None:
        self._budget.set_interactive_max(p.interactive_max)
        self._budget.set_heavy_max(p.heavy_max)
        self._runtime.micro_delay_short_ms = int(p.micro_delay_short_ms)
        self._runtime.micro_delay_medium_ms = int(p.micro_delay_medium_ms)
        self._runtime.micro_delay_long_ms = int(p.micro_delay_long_ms)
        self._runtime.micro_delay_xlong_ms = int(p.micro_delay_xlong_ms)
        self._runtime.heavy_reject_backoff_ms = int(p.heavy_reject_backoff_ms)

    def _apply_starvation(self, now_ms: int) -> None:
        thr = self._runtime.starvation_ms
        for r in list(self._queues.heavy):
            if r.status != "queued" or r.promoted:
                continue
            if now_ms - r.enqueued_at_ms > thr:
                r.promoted = True
                self._events.append(
                    "promoted",
                    r.request_id,
                    detail={"wait_ms": now_ms - r.enqueued_at_ms},
                )
                self._metrics.promoted_total += 1
                logger.info("promoted heavy id=%s", r.request_id)

    async def _on_worker_budget_released(self) -> None:
        await self._dispatch_round("completion")

    async def _on_dispatch_task_complete(self, sched: ScheduledRequest) -> None:
        if sched.submit_time_ms > 0 and sched.status == "completed":
            lat = float(self._now_ms() - sched.submit_time_ms)
            self._record_completion_latency(lat)
        if not getattr(sched, "quota_direct_short", False):
            return
        async with self._lock:
            self._direct_short_inflight = max(0, self._direct_short_inflight - 1)

    def _quota_max_direct_short_inflight_int(self) -> int:
        if self._quota_max_direct_short_inflight < 0:
            return 10**9
        return int(self._quota_max_direct_short_inflight)

    def _any_queued_scheduler_work(self) -> bool:
        for r in self._queues.interactive:
            if r.status == "queued":
                return True
        for r in self._queues.heavy:
            if r.status == "queued":
                return True
        return False

    def _oldest_queued_age_ms(self, now: int) -> int:
        mx = 0
        for r in list(self._queues.interactive) + list(self._queues.heavy):
            if r.status == "queued":
                mx = max(mx, now - r.enqueued_at_ms)
        return mx

    def _heavy_floor_evaluate(self, now: int) -> Tuple[bool, str]:
        if not self._any_queued_scheduler_work():
            return False, ""
        oldest = self._oldest_queued_age_ms(now)
        if oldest > self._quota_heavy_floor_max_wait_ms:
            return True, "oldest_age_exceeded"
        if self._consecutive_direct_short >= self._quota_heavy_floor_after_k:
            return True, "consecutive_k_short"
        if self._last_scheduler_dispatch_ms > 0 and (
            now - self._last_scheduler_dispatch_ms
        ) >= self._quota_heavy_floor_silence_ms:
            return True, "scheduler_silence"
        return False, ""

    def _record_heavy_floor_trigger(self, reason: str) -> None:
        self._heavy_floor_trigger_total += 1
        self._heavy_floor_reason_counts[reason] += 1

    def _on_scheduler_path_dispatched(self, now: int) -> None:
        self._consecutive_direct_short = 0
        self._last_scheduler_dispatch_ms = now
        self._scheduler_path_dispatch_total += 1

    @staticmethod
    def _actual_bucket_group(bucket: str) -> str:
        if bucket == "short":
            return "short"
        if bucket == "medium":
            return "medium"
        return "heavy"

    def _resolve_actual_path_type(self, r: ScheduledRequest) -> str:
        b = r.profile.size_bucket
        is_direct = (r.path_type or "").lower() == "direct"
        if is_direct:
            if b == "short":
                return "short_direct"
            if b == "medium":
                return "medium_direct"
            return "heavy_direct"
        if b == "short":
            return "short_scheduled"
        if b == "medium":
            return "medium_scheduled"
        return "heavy_scheduled"

    def _can_hybrid_short_direct(self) -> bool:
        thr = max(1, int(self._runtime.mock.threshold_tokens))
        inflight = int(self._budget.interactive_current) + int(self._budget.heavy_current)
        load = float(inflight) / float(thr)
        if load >= self._hybrid_short_load_max:
            return False
        cap = max(1, int(self._settings.max_inflight_tokens))
        if inflight >= cap:
            return False
        return True

    def _should_hybrid_short_direct(self, bucket: str) -> bool:
        if bucket != "short":
            return False
        if self._dispatch_mode == "scheduler_path_only":
            return False
        if self._dispatch_mode not in (
            "short_direct_heavy_scheduled",
            "short_direct_heavy_adaptive",
        ):
            return False
        return self._can_hybrid_short_direct()

    def _dispatch_event_detail(
        self, r: ScheduledRequest, now: int, trigger: str
    ) -> Dict[str, Any]:
        base = self._dispatch_detail(r, now)
        qb = base.get("queue_delay_breakdown_by_bucket") or {}
        wtick = float(qb.get("waiting_for_tick_ms") or 0)
        out = dict(base)
        out.update(
            {
                "path_type": r.path_type or "scheduler",
                "entered_queue": r.entered_queue,
                "used_worker_queue": r.used_worker_queue,
                "dispatch_trigger_source": trigger,
                "waited_for_tick_ms": wtick,
                "submit_time_ms": r.submit_time_ms,
                "deadline_at_ms": r.deadline_at_ms,
                "deadline_override_triggered": r.deadline_override_triggered,
            }
        )
        return out

    def _threshold_tokens_int(self) -> int:
        return max(
            1,
            int(
                self._congestion_ctrl.threshold_tokens_override
                or self._runtime.mock.threshold_tokens
            ),
        )

    async def _ground_truth_obs(self) -> Dict[str, Any]:
        n_req, n_tok = await self._congestion.snapshot()
        cf = float(self._provider.get_last_congestion_factor())
        thr = self._threshold_tokens_int()
        pl = self._congestion_ctrl.get_provider_load(n_req, n_tok, cf, thr)
        plvl = self._congestion_ctrl.get_congestion_level_from_provider(pl)
        sm = self._congestion_ctrl.state.current_level
        return {
            "scheduler_mode_at_decision": sm,
            "provider_inflight_requests_at_dispatch": n_req,
            "provider_inflight_tokens_at_dispatch": n_tok,
            "provider_congestion_factor_at_dispatch": round(cf, 6),
            "provider_normalized_load": round(pl, 6),
            "provider_level_at_signal": plvl,
        }

    async def _full_dispatch_detail(
        self, r: ScheduledRequest, now: int, trigger: str
    ) -> Dict[str, Any]:
        base = self._dispatch_event_detail(r, now, trigger)
        obs = await self._ground_truth_obs()
        qb = base.get("queue_delay_breakdown_by_bucket") or {}
        wtick = float(qb.get("waiting_for_tick_ms") or 0.0)
        out: Dict[str, Any] = {**base, **obs}
        out["actual_path_type"] = self._resolve_actual_path_type(r)
        out["actual_bucket_group"] = self._actual_bucket_group(r.profile.size_bucket)
        out["entered_queue"] = bool(r.entered_queue)
        out["waited_for_tick_ms"] = wtick
        out["dispatch_trigger_source"] = trigger
        out["heavy_floor_triggered"] = bool(r.heavy_floor_triggered)
        out["heavy_floor_trigger_reason"] = r.heavy_floor_trigger_reason or ""
        if r.short_scheduled_reason:
            out["short_scheduled_reason"] = r.short_scheduled_reason
        if r.scheduler_mode_at_enqueue:
            out["scheduler_mode_at_enqueue"] = r.scheduler_mode_at_enqueue
        if r.provider_level_at_enqueue:
            out["provider_level_at_enqueue"] = r.provider_level_at_enqueue
        out["predicted_cost"] = r.predicted_cost
        out["dispatch_score"] = round(r.dispatch_score, 6)
        out["slowdown_at_dispatch"] = round(r.slowdown_at_dispatch, 6)
        out["normalized_size_at_dispatch"] = round(r.normalized_size_at_dispatch, 6)
        out["urgency_at_dispatch"] = round(r.urgency_at_dispatch, 6)
        out["waiting_at_dispatch_ms"] = r.waiting_at_dispatch_ms
        # region agent log
        _agent_dbg(
            "H2",
            "engine.py:_full_dispatch_detail",
            "dispatch_detail",
            {
                "rid": r.request_id,
                "actual_path_type": out.get("actual_path_type"),
                "plvl": obs.get("provider_level_at_signal"),
            },
        )
        # endregion
        return out

    def _dispatch_diag_payload(self) -> Dict[str, Any]:
        return {
            "dispatch_mode": self._dispatch_mode,
            "hybrid_short_load_max": self._hybrid_short_load_max,
            "quota": {
                "direct_short_inflight": self._direct_short_inflight,
                "direct_short_inflight_peak": self._direct_short_inflight_peak,
                "consecutive_direct_short": self._consecutive_direct_short,
                "scheduler_path_dispatch_total": self._scheduler_path_dispatch_total,
                "heavy_floor_trigger_total": self._heavy_floor_trigger_total,
                "heavy_floor_reason_counts": dict(self._heavy_floor_reason_counts),
                "oldest_scheduler_queue_age_p95_ms": self._p95_oldest_scheduler_age(),
            },
        }

    def _p95_oldest_scheduler_age(self) -> float:
        s = sorted(self._oldest_scheduler_age_samples)
        if not s:
            return 0.0
        n = len(s)
        k = (n - 1) * 0.95
        lo = int(k)
        hi = min(lo + 1, n - 1)
        w = k - lo
        return float(s[lo] * (1 - w) + s[hi] * w)

    async def _submit_direct_dispatch(
        self,
        *,
        rid: str,
        profile: RequestProfile,
        bucket: str,
        exp_class: Optional[str],
        payload: Dict[str, Any],
        now: int,
        reason: str,
        quota_direct_short: bool = False,
        sim_workload_p50: int = 0,
    ) -> str:
        """立即派发：不进入 DualQueues，不等待 tick；仍走同一 DispatchWorker。"""
        sched = ScheduledRequest(
            request_id=rid,
            profile=profile,
            queue_type="interactive",
            enqueued_at_ms=now,
            release_at_ms=now,
            promoted=False,
            status="dispatched",
            reserved_cost=0,
            submit_payload=dict(payload),
            budget_pool="interactive",
            skip_budget_release=True,
            last_budget_mark_ms=now,
            path_type="direct",
            entered_queue=False,
            dispatch_trigger_source="arrival",
            used_worker_queue=False,
            quota_direct_short=quota_direct_short,
            sim_workload_p50=int(sim_workload_p50 or 0),
        )
        async with self._lock:
            gt = await self._ground_truth_obs()
            gt["actual_path_type"] = self._resolve_actual_path_type(sched)
            gt["actual_bucket_group"] = self._actual_bucket_group(bucket)
            gt["entered_queue"] = False
            gt["waited_for_tick_ms"] = 0.0
            gt["dispatch_trigger_source"] = "arrival"
            gt["heavy_floor_triggered"] = False
            gt["heavy_floor_trigger_reason"] = ""
            trace = {
                "path_type": "direct",
                "entered_queue": False,
                "used_worker_queue": False,
                "dispatch_trigger_source": "arrival",
                "waited_for_tick_ms": 0.0,
                "queue_delay_breakdown_by_bucket": {
                    "waiting_for_release_ms": 0.0,
                    "waiting_for_budget_ms": 0.0,
                    "waiting_for_backoff_ms": 0.0,
                    "waiting_for_tick_ms": 0.0,
                },
                **gt,
            }
            if quota_direct_short:
                self._direct_short_inflight += 1
                self._direct_short_inflight_peak = max(
                    self._direct_short_inflight_peak, self._direct_short_inflight
                )
                self._consecutive_direct_short += 1
            # region agent log
            _agent_dbg(
                "H1",
                "engine.py:_submit_direct_dispatch",
                "direct_trace",
                {"rid": rid, "reason": reason, "apt": trace.get("actual_path_type")},
            )
            # endregion
            self._repo.put(sched)
            self._metrics.record_dispatch_path(
                path_type="direct",
                trigger="arrival",
                size_bucket=bucket,
                entered_queue=False,
            )
            self._events.append(
                "enqueued",
                rid,
                detail={
                    "naive": True,
                    "direct_dispatch": True,
                    "reason": reason,
                    "size_bucket": bucket,
                    "reserved_cost": 0,
                    "exp_workload_class": exp_class,
                    **trace,
                },
            )
            self._events.append(
                "dispatched",
                rid,
                detail={
                    "naive": True,
                    "direct_dispatch": True,
                    "reason": reason,
                    "reserved_cost": 0,
                    **trace,
                },
            )
            self._metrics.dispatched_total += 1
        task = asyncio.create_task(self._worker.run(sched))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return rid

    def _dispatch_detail(self, r: ScheduledRequest, now: int) -> Dict[str, Any]:
        waiting_for_release_ms = max(0, r.release_at_ms - r.enqueued_at_ms)
        after_ready = max(0, now - r.release_at_ms)
        wb = r.accum_budget_wait_ms
        wbo = r.accum_backoff_wait_ms
        wtick = max(0, after_ready - wb - wbo)
        return {
            "reserved_cost": r.reserved_cost,
            "promoted": r.promoted,
            "queue_type": r.queue_type,
            "budget_pool": r.budget_pool,
            "queue_delay_breakdown_by_bucket": {
                "waiting_for_release_ms": waiting_for_release_ms,
                "waiting_for_budget_ms": wb,
                "waiting_for_backoff_ms": wbo,
                "waiting_for_tick_ms": wtick,
            },
        }

    async def submit(self, payload: Dict[str, Any], *, naive: bool = False) -> str:
        pl = dict(payload)
        client_raw = pl.pop("client_request_id", None)
        exp_class = pl.pop("exp_workload_class", None)
        rid = _sanitize_client_request_id(client_raw) or uuid.uuid4().hex
        self._submitted_total += 1

        pred = await self._predictor.predict(_predict_body(pl))
        dbg = pred.get("debug_info") or {}
        prompt_tokens = int(dbg.get("prompt_tokens") or 0)
        bucket = str(pred["size_bucket"])
        p50 = int(pred["expected_output_tokens_p50"])
        p90 = int(pred["expected_output_tokens_p90"])
        risk = float(pred["risk_score"])

        if exp_class:
            bucket, prompt_tokens, p50, p90, risk = apply_experiment_workload_override(
                rid, exp_class, prompt_tokens
            )

        workload_bucket = str(bucket)
        raw_p50, raw_p90, raw_risk = p50, p90, risk
        sim_workload_p50 = int(raw_p50) if exp_class else 0
        p50, p90, risk, bucket = apply_information_ablation(
            rid,
            str(self._runtime.prior_mode or "coarse"),
            workload_bucket,
            raw_p50,
            raw_p90,
            raw_risk,
        )
        p50, p90 = apply_prediction_noise_to_priors(
            rid, float(self._runtime.prediction_noise_level or 0.0), p50, p90
        )

        profile = RequestProfile(
            request_id=rid,
            prompt_tokens=prompt_tokens,
            size_bucket=bucket,
            expected_output_tokens_p50=p50,
            expected_output_tokens_p90=p90,
            risk_score=risk,
        )
        reserved_cost = reserved_cost_for_bucket(prompt_tokens, p50, p90, bucket)
        now = self._now_ms()
        short_q_floor: Optional[str] = None
        short_q_sched: Optional[str] = None
        if (
            not naive
            and self._adaptive_enabled
            and self._congestion_ctrl.params_for_level(
                self._congestion_ctrl.state.current_level
            ).zero_reserved_cost
        ):
            reserved_cost = 0

        if naive:
            return await self._submit_direct_dispatch(
                rid=rid,
                profile=profile,
                bucket=bucket,
                exp_class=exp_class,
                payload=payload,
                now=now,
                reason="direct_naive",
                sim_workload_p50=sim_workload_p50,
            )

        if self._dispatch_mode == "hard_short_bypass" and bucket == "short":
            return await self._submit_direct_dispatch(
                rid=rid,
                profile=profile,
                bucket=bucket,
                exp_class=exp_class,
                payload=payload,
                now=now,
                reason="hard_short_bypass",
                sim_workload_p50=sim_workload_p50,
            )

        if self._dispatch_mode == "adaptive_provider_aware" and bucket == "short":
            _ao = await self._ground_truth_obs()
            _plv = str(_ao.get("provider_level_at_signal") or "")
            if _plv in ("free", "mild"):
                return await self._submit_direct_dispatch(
                    rid=rid,
                    profile=profile,
                    bucket=bucket,
                    exp_class=exp_class,
                    payload=payload,
                    now=now,
                    reason="adaptive_provider_aware_short_direct",
                    sim_workload_p50=sim_workload_p50,
                )
            # region agent log
            _agent_dbg(
                "H4",
                "engine.py:submit",
                "adaptive_short_scheduler",
                {"rid": rid, "provider_level": _plv},
            )
            # endregion

        if self._dispatch_mode == "quota_short_bypass_with_heavy_floor" and bucket == "short":
            obs = await self._ground_truth_obs()
            pl = float(obs.get("provider_normalized_load") or 0.0)
            load_ok = pl < self._quota_direct_short_load_threshold
            cap = self._quota_max_direct_short_inflight_int()
            inflight_ok = self._direct_short_inflight < cap
            floor_need, floor_reason = self._heavy_floor_evaluate(now)
            if floor_need and self._any_queued_scheduler_work():
                self._record_heavy_floor_trigger(floor_reason)
                short_q_floor = floor_reason
            elif load_ok and inflight_ok:
                return await self._submit_direct_dispatch(
                    rid=rid,
                    profile=profile,
                    bucket=bucket,
                    exp_class=exp_class,
                    payload=payload,
                    now=now,
                    reason="quota_short_direct",
                    quota_direct_short=True,
                    sim_workload_p50=sim_workload_p50,
                )
            else:
                short_q_sched = "load_threshold" if not load_ok else "inflight_cap"

        if self._should_hybrid_short_direct(bucket):
            return await self._submit_direct_dispatch(
                rid=rid,
                profile=profile,
                bucket=bucket,
                exp_class=exp_class,
                payload=payload,
                now=now,
                reason="hybrid_short_direct",
                sim_workload_p50=sim_workload_p50,
            )

        if self._structure_ablation_mode == "fastpath_only" and bucket == "short":
            return await self._submit_direct_dispatch(
                rid=rid,
                profile=profile,
                bucket=bucket,
                exp_class=exp_class,
                payload=payload,
                now=now,
                reason="fastpath_only_short",
                sim_workload_p50=sim_workload_p50,
            )

        if self._structure_ablation_mode == "naive_with_framework":
            reserved_cost = 0
        elif self._structure_ablation_mode == "fastpath_only" and bucket != "short":
            reserved_cost = 0

        _olc_action: Optional[str] = None
        _olc_backoff: int = 0
        if self._overload.cfg.enabled and bucket in ("medium", "long", "xlong"):
            sig = self._build_overload_signals()
            _olc_uniform = (
                1 if str(self._runtime.prior_mode or "").lower() == "none" else None
            )
            action, score = self._overload.decide(
                bucket, sig, now, uniform_overload_severity=_olc_uniform
            )
            if action == "reject":
                self._olc_reject_total += 1
                sched_rej = ScheduledRequest(
                    request_id=rid, profile=profile, queue_type="heavy",
                    enqueued_at_ms=now, release_at_ms=now, promoted=False,
                    status="completed", reserved_cost=0, submit_payload=dict(payload),
                    budget_pool="heavy", skip_budget_release=True,
                    last_budget_mark_ms=now, path_type="rejected",
                    entered_queue=False, dispatch_trigger_source="overload_reject",
                    submit_time_ms=now, predicted_cost=compute_predicted_cost(
                        profile.prompt_tokens, profile.expected_output_tokens_p50),
                    sim_workload_p50=sim_workload_p50,
                )
                self._repo.put(sched_rej)
                self._events.append(
                    "rejected", rid,
                    detail={"reason": "overload_reject", "bucket": bucket,
                            "overload_score": round(score, 6)},
                )
                self._events.append("completed", rid, detail={
                    "result": {"overload_rejected": True}, "response_time_ms": 0,
                })
                self._metrics.completed_total += 1
                return rid
            if action == "defer":
                self._olc_defer_total += 1
                _olc_action = "defer"
                _olc_backoff = max(50, int(self._overload.cfg.defer_backoff_ms))
                self._events.append(
                    "deferred", rid,
                    detail={"reason": "overload_defer", "bucket": bucket,
                            "overload_score": round(score, 6), "backoff_ms": _olc_backoff},
                )

        qtype = queue_type_from_bucket(bucket)
        pool: Any = "interactive" if bucket == "short" else "heavy"
        _is_unified = self._dispatch_mode in ("slowdown_aware_unified", "capacity_partitioned", "true_capacity_partitioned", "strict_slot_partitioned", "drr_fair", "adaptive_drr")
        if _is_unified:
            release_at = now + _olc_backoff
        elif self._structure_ablation_mode == "naive_with_framework":
            release_at = now
        elif (
            self._structure_ablation_mode == "fastpath_only"
            and bucket != "short"
        ):
            release_at = now
        elif self._adaptive_enabled and self._congestion_ctrl.state.current_level == "free":
            release_at = now
        elif qtype == "interactive":
            release_at = now
        else:
            release_at = now + micro_delay_for_heavy_bucket(self._runtime, bucket)

        dec_obs = await self._ground_truth_obs()
        submit_time_ms = now
        deadline_at_ms = 0
        if (
            self._runtime.deadline_aware_scheduling_enabled
            or self._runtime.deadline_completion_enabled
        ):
            deadline_at_ms = now + deadline_budget_ms_for_bucket(
                self._runtime, rid, bucket
            )
        sched = ScheduledRequest(
            request_id=rid,
            profile=profile,
            queue_type=qtype,
            enqueued_at_ms=now,
            release_at_ms=release_at,
            promoted=False,
            status="queued",
            reserved_cost=reserved_cost,
            submit_payload=dict(payload),
            budget_pool=pool,
            skip_budget_release=False,
            last_budget_mark_ms=release_at,
            next_retry_at_ms=0,
            path_type="scheduler",
            entered_queue=True,
            used_worker_queue=True,
            dispatch_trigger_source="",
            scheduler_mode_at_enqueue=str(dec_obs.get("scheduler_mode_at_decision", "")),
            provider_level_at_enqueue=str(dec_obs.get("provider_level_at_signal", "")),
            heavy_floor_triggered=short_q_floor is not None,
            heavy_floor_trigger_reason=short_q_floor or "",
            short_scheduled_reason=short_q_sched or "",
            submit_time_ms=submit_time_ms,
            deadline_at_ms=deadline_at_ms,
            predicted_cost=compute_predicted_cost(profile.prompt_tokens, profile.expected_output_tokens_p50),
            sim_workload_p50=sim_workload_p50,
        )

        async with self._lock:
            self._repo.put(sched)
            self._queues.enqueue(sched)
            self._events.append(
                "enqueued",
                rid,
                detail={
                    "queue_type": qtype,
                    "size_bucket": bucket,
                    "reserved_cost": reserved_cost,
                    "release_at_ms": release_at,
                    "budget_pool": pool,
                    "exp_workload_class": exp_class,
                    "structure_ablation": self._structure_ablation_mode,
                },
            )
            if qtype == "heavy" and release_at > now:
                self._events.append(
                    "delayed",
                    rid,
                    detail={"release_at_ms": release_at, "delay_ms": release_at - now},
                )

        await self._dispatch_round("arrival")
        return rid

    async def _dispatch_round(self, trigger: str) -> Dict[str, Any]:
        to_run: List[ScheduledRequest] = []
        async with self._lock:
            now = self._now_ms()
            if self._adaptive_enabled:
                if self._use_provider_adaptive:
                    n_req, n_tok = await self._congestion.snapshot()
                    cf = float(self._provider.get_last_congestion_factor())
                    thr = self._threshold_tokens_int()
                    pl_load = self._congestion_ctrl.get_provider_load(
                        n_req, n_tok, cf, thr
                    )
                    pl_lvl = self._congestion_ctrl.get_congestion_level_from_provider(
                        pl_load
                    )
                    self._congestion_ctrl.record_provider_tick(now, pl_load, pl_lvl)
                    level = self._congestion_ctrl.map_provider_level_to_adaptive_mode(
                        pl_lvl
                    )
                    self._apply_adaptive_runtime_params(
                        self._congestion_ctrl.params_for_level(level)
                    )
                    if pl_lvl in ("free", "mild"):
                        for r in list(self._queues.interactive) + list(
                            self._queues.heavy
                        ):
                            if r.status == "queued" and r.release_at_ms > now:
                                r.release_at_ms = now
                else:
                    load = self._congestion_ctrl.get_system_load(
                        self._budget,
                        self._runtime,
                        self._provider.get_last_congestion_factor(),
                    )
                    level = self._congestion_ctrl.level_from_load(load)
                    self._congestion_ctrl.record_tick(now, load, level)
                    self._apply_adaptive_runtime_params(
                        self._congestion_ctrl.params_for_level(level)
                    )
                    if level == "free":
                        for r in list(self._queues.interactive) + list(
                            self._queues.heavy
                        ):
                            if r.status == "queued" and r.release_at_ms > now:
                                r.release_at_ms = now
            if self._structure_ablation_mode not in (
                "naive_with_framework",
                "fastpath_only",
            ):
                self._apply_starvation(now)
                self._apply_heavy_age_promotions(now)

            if self._dispatch_mode == "adaptive_drr":
                await self._dispatch_adaptive_drr(now, trigger, to_run)
            elif self._dispatch_mode == "drr_fair":
                await self._dispatch_drr_fair(now, trigger, to_run)
            elif self._dispatch_mode == "strict_slot_partitioned":
                await self._dispatch_strict_slot_partitioned(now, trigger, to_run)
            elif self._dispatch_mode == "true_capacity_partitioned":
                await self._dispatch_true_capacity_partitioned(now, trigger, to_run)
            elif self._dispatch_mode == "capacity_partitioned":
                await self._dispatch_capacity_partitioned(now, trigger, to_run)
            elif self._dispatch_mode == "slowdown_aware_unified":
                candidates: List[ScheduledRequest] = []
                for r in list(self._queues.interactive):
                    if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                        candidates.append(r)
                for r in list(self._queues.heavy):
                    if r.status == "queued" and r.release_at_ms <= now and r.next_retry_at_ms <= now:
                        candidates.append(r)
                if candidates:
                    ref_cost = compute_reference_cost(
                        [c.predicted_cost for c in candidates],
                        float(self._runtime.score_reference_cost_fallback),
                    )
                    scored = [
                        (r, self._unified_score(r, now, ref_cost)) for r in candidates
                    ]
                    scored.sort(key=lambda x: (-x[1], x[0].enqueued_at_ms))
                    debug_log_candidates: Optional[List[Dict[str, Any]]] = None
                    if self._runtime.unified_score_debug:
                        debug_log_candidates = [
                            {
                                "request_id": r.request_id,
                                "bucket": r.profile.size_bucket,
                                "predicted_cost": r.predicted_cost,
                                "waiting_ms": max(0, now - r.enqueued_at_ms),
                                "score": round(s, 6),
                            }
                            for r, s in scored
                        ]
                    first_dispatched_score: Optional[float] = None
                    for r, score in scored:
                        bk = r.profile.size_bucket
                        if r.queue_type == "interactive":
                            if not self._budget.try_reserve_interactive(r.reserved_cost):
                                _bump_budget_wait(r, now)
                                self._metrics.short_budget_blocked_total += 1
                                continue
                            removed = self._queues.remove_from_interactive(r.request_id)
                            if removed is None:
                                self._budget.release_interactive(r.reserved_cost)
                                continue
                        else:
                            if not self._budget.try_reserve_heavy(r.reserved_cost, bk):
                                _bump_budget_wait(r, now)
                                self._metrics.heavy_budget_blocked_total += 1
                                continue
                            removed = self._queues.remove_from_heavy(r.request_id)
                            if removed is None:
                                self._budget.release_heavy(r.reserved_cost, bk)
                                continue
                        wait_ms = max(0, now - removed.enqueued_at_ms)
                        pc = max(1, removed.predicted_cost)
                        removed.dispatch_score = score
                        removed.waiting_at_dispatch_ms = wait_ms
                        removed.slowdown_at_dispatch = float(wait_ms + pc) / float(pc)
                        removed.normalized_size_at_dispatch = float(pc) / max(1.0, ref_cost)
                        if removed.deadline_at_ms > 0:
                            slack = float(removed.deadline_at_ms - now - pc)
                            removed.urgency_at_dispatch = max(0.0, -slack / float(pc))
                        removed.status = "dispatched"
                        removed.dispatch_trigger_source = trigger
                        to_run.append(removed)
                        self._metrics.record_dispatch_path(
                            path_type=removed.path_type or "scheduler",
                            trigger=trigger,
                            size_bucket=bk,
                            entered_queue=removed.entered_queue,
                        )
                        self._events.append(
                            "dispatched",
                            removed.request_id,
                            detail=await self._full_dispatch_detail(removed, now, trigger),
                        )
                        self._metrics.dispatched_total += 1
                        self._metrics.record_slowdown_sample(bk, removed.slowdown_at_dispatch)
                        self._metrics.record_score_sample(bk, score)
                        if first_dispatched_score is None:
                            first_dispatched_score = score
                    if self._runtime.unified_score_debug and debug_log_candidates is not None:
                        dispatched_ids = {r.request_id for r in to_run}
                        _agent_dbg(
                            "UNIFIED",
                            "engine._dispatch_round:unified",
                            "score_candidates",
                            {
                                "candidates": debug_log_candidates[:20],
                                "dispatched_ids": list(dispatched_ids)[:20],
                                "first_dispatched_score": first_dispatched_score,
                                "max_score": scored[0][1] if scored else None,
                                "score_violation": (
                                    first_dispatched_score is not None
                                    and scored
                                    and abs(first_dispatched_score - scored[0][1]) > 1e-9
                                ),
                            },
                        )
            else:
                h_kw = self._heavy_dispatch_kw(now)
                burst_lim = int(self._runtime.heavy_burst_dispatch_per_round)

                if self._dispatch_mode == "quota_short_bypass_with_heavy_floor":
                    need, floor_reason = self._heavy_floor_evaluate(now)
                    if need and self._any_queued_scheduler_work():
                        for r in self._prioritize_heavy_tier_feasible(
                            list(self._queues.iter_heavy_dispatch_order(now, **h_kw))
                        ):
                            if r.next_retry_at_ms > now:
                                continue
                            bk = r.profile.size_bucket
                            if not self._budget.try_reserve_heavy(r.reserved_cost, bk):
                                could_total = self._budget.heavy_current + r.reserved_cost <= self._budget.heavy_max
                                if could_total:
                                    # region agent log
                                    _agent_dbg(
                                        "H-T1",
                                        "engine._dispatch_round:quota_floor",
                                        "heavy_tier_bucket_cap",
                                        {"request_id": r.request_id, "bucket": bk},
                                    )
                                    # endregion
                                _bump_budget_wait(r, now)
                                self._metrics.heavy_budget_blocked_total += 1
                                if bk in self._metrics.retry_count_by_bucket:
                                    self._metrics.retry_count_by_bucket[bk] += 1
                                self._metrics.rejected_budget_total += 1
                                bo = int(self._runtime.heavy_reject_backoff_ms)
                                if bo > 0:
                                    r.accum_backoff_wait_ms += bo
                                    r.next_retry_at_ms = now + bo
                                self._events.append(
                                    "rejected",
                                    r.request_id,
                                    detail={
                                        "reason": "heavy_budget_exceeded",
                                        "reserved_cost": r.reserved_cost,
                                        "heavy_current": self._budget.heavy_current,
                                        "heavy_max": self._budget.heavy_max,
                                        "next_retry_at_ms": r.next_retry_at_ms if bo > 0 else None,
                                    },
                                )
                                continue
                            removed = self._queues.remove_from_heavy(r.request_id)
                            if removed is None:
                                self._budget.release_heavy(r.reserved_cost, bk)
                                continue
                            removed.status = "dispatched"
                            removed.dispatch_trigger_source = trigger
                            to_run.append(removed)
                            self._metrics.record_dispatch_path(
                                path_type=removed.path_type or "scheduler",
                                trigger=trigger,
                                size_bucket=removed.profile.size_bucket,
                                entered_queue=removed.entered_queue,
                            )
                            self._events.append(
                                "dispatched",
                                removed.request_id,
                                detail=await self._full_dispatch_detail(removed, now, trigger),
                            )
                            self._metrics.dispatched_total += 1
                            if self._runtime.heavy_scheduler_mode == "urgency_priority":
                                self._metrics.record_urgency_score_sample(
                                    self._heavy_priority_score(removed, now)
                                )
                            if bk == "xlong":
                                self._heavy_non_xlong_streak = 0
                            else:
                                self._heavy_non_xlong_streak += 1
                            self._on_scheduler_path_dispatched(now)
                            break

                for r in list(self._queues.iter_interactive_ready(now)):
                    if r.next_retry_at_ms > now:
                        continue
                    if not self._budget.try_reserve_interactive(r.reserved_cost):
                        _bump_budget_wait(r, now)
                        self._metrics.short_budget_blocked_total += 1
                        self._metrics.retry_count_by_bucket["short"] += 1
                        self._metrics.rejected_budget_total += 1
                        self._events.append(
                            "rejected",
                            r.request_id,
                            detail={
                                "reason": "interactive_budget_exceeded",
                                "reserved_cost": r.reserved_cost,
                                "interactive_current": self._budget.interactive_current,
                                "interactive_max": self._budget.interactive_max,
                            },
                        )
                        continue

                    removed = self._queues.remove_from_interactive(r.request_id)
                    if removed is None:
                        self._budget.release_interactive(r.reserved_cost)
                        continue

                    removed.status = "dispatched"
                    removed.dispatch_trigger_source = trigger
                    to_run.append(removed)
                    self._metrics.record_dispatch_path(
                        path_type=removed.path_type or "scheduler",
                        trigger=trigger,
                        size_bucket=removed.profile.size_bucket,
                        entered_queue=removed.entered_queue,
                    )
                    self._events.append(
                        "dispatched",
                        removed.request_id,
                        detail=await self._full_dispatch_detail(removed, now, trigger),
                    )
                    self._metrics.dispatched_total += 1
                    if self._dispatch_mode == "quota_short_bypass_with_heavy_floor":
                        self._on_scheduler_path_dispatched(now)

                heavy_dispatched_round = 0
                heavy_list = list(self._queues.iter_heavy_dispatch_order(now, **h_kw))
                eff_k = effective_xlong_dispatch_every_k(self._runtime)
                if eff_k > 0 and self._heavy_non_xlong_streak >= eff_k - 1:
                    xlong_pick: Optional[ScheduledRequest] = None
                    for xr in self._queues.heavy_xlong:
                        if (
                            xr.status == "queued"
                            and xr.release_at_ms <= now
                            and xr.next_retry_at_ms <= now
                        ):
                            xlong_pick = xr
                            break
                    if xlong_pick is not None and heavy_list and heavy_list[0] is not xlong_pick:
                        try:
                            heavy_list.remove(xlong_pick)
                        except ValueError:
                            pass
                        else:
                            heavy_list.insert(0, xlong_pick)
                heavy_list = self._prioritize_heavy_tier_feasible(heavy_list)
                for r in heavy_list:
                    if burst_lim > 0 and heavy_dispatched_round >= burst_lim:
                        break
                    if r.next_retry_at_ms > now:
                        continue
                    bk = r.profile.size_bucket
                    if not self._budget.try_reserve_heavy(r.reserved_cost, bk):
                        could_total = self._budget.heavy_current + r.reserved_cost <= self._budget.heavy_max
                        if could_total:
                            # region agent log
                            _agent_dbg(
                                "H-T1",
                                "engine._dispatch_round:heavy_main",
                                "heavy_tier_bucket_cap",
                                {"request_id": r.request_id, "bucket": bk},
                            )
                            # endregion
                        _bump_budget_wait(r, now)
                        self._metrics.heavy_budget_blocked_total += 1
                        if bk in self._metrics.retry_count_by_bucket:
                            self._metrics.retry_count_by_bucket[bk] += 1
                        self._metrics.rejected_budget_total += 1
                        bo = int(self._runtime.heavy_reject_backoff_ms)
                        if bo > 0:
                            r.accum_backoff_wait_ms += bo
                            r.next_retry_at_ms = now + bo
                        self._events.append(
                            "rejected",
                            r.request_id,
                            detail={
                                "reason": "heavy_budget_exceeded",
                                "reserved_cost": r.reserved_cost,
                                "heavy_current": self._budget.heavy_current,
                                "heavy_max": self._budget.heavy_max,
                                "next_retry_at_ms": r.next_retry_at_ms if bo > 0 else None,
                            },
                        )
                        continue

                    removed = self._queues.remove_from_heavy(r.request_id)
                    if removed is None:
                        self._budget.release_heavy(r.reserved_cost, bk)
                        continue

                    removed.status = "dispatched"
                    removed.dispatch_trigger_source = trigger
                    to_run.append(removed)
                    self._metrics.record_dispatch_path(
                        path_type=removed.path_type or "scheduler",
                        trigger=trigger,
                        size_bucket=removed.profile.size_bucket,
                        entered_queue=removed.entered_queue,
                    )
                    self._events.append(
                        "dispatched",
                        removed.request_id,
                        detail=await self._full_dispatch_detail(removed, now, trigger),
                    )
                    self._metrics.dispatched_total += 1
                    heavy_dispatched_round += 1
                    if self._runtime.heavy_scheduler_mode == "urgency_priority":
                        self._metrics.record_urgency_score_sample(
                            self._heavy_priority_score(removed, now)
                        )
                    if bk == "xlong":
                        self._heavy_non_xlong_streak = 0
                    else:
                        self._heavy_non_xlong_streak += 1
                    if self._dispatch_mode == "quota_short_bypass_with_heavy_floor":
                        self._on_scheduler_path_dispatched(now)

                if (
                    self._dispatch_mode == "quota_short_bypass_with_heavy_floor"
                    and self._any_queued_scheduler_work()
                ):
                    self._oldest_scheduler_age_samples.append(
                        self._oldest_queued_age_ms(now)
                    )
                    if len(self._oldest_scheduler_age_samples) > 8000:
                        self._oldest_scheduler_age_samples = self._oldest_scheduler_age_samples[
                            -4000:
                        ]

            self._metrics.record_budget_usage_sample(
                now,
                self._budget.interactive_current,
                self._budget.heavy_current,
            )

            snap = self._metrics.snapshot(
                interactive_queue_size=self._queues.interactive_size(),
                heavy_queue_size=self._queues.heavy_size(),
                interactive_reserved_tokens=self._budget.interactive_current,
                heavy_reserved_tokens=self._budget.heavy_current,
                interactive_max_tokens=self._budget.interactive_max,
                heavy_max_tokens=self._budget.heavy_max,
                include_series=True,
                adaptive=self._adaptive_metrics_payload(),
                structure_ablation=self._structure_metrics_payload(),
                dispatch_diagnostics=self._dispatch_diag_payload(),
                tiered_scheduler=self._tiered_scheduler_metrics(now),
                completion_guarantee=self._completion_guarantee_metrics(now),
            )
            self._tc_metrics_overlay(snap)

        for r in to_run:
            task = asyncio.create_task(self._worker.run(r))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

        return {"dispatched_this_round": len(to_run), "metrics": snap}

    async def tick(self) -> Dict[str, Any]:
        out = await self._dispatch_round("tick")
        if "dispatched_this_round" in out:
            return {
                "dispatched_this_tick": out["dispatched_this_round"],
                "metrics": out["metrics"],
            }
        return out

    def get_status(self, request_id: str) -> Optional[Dict[str, Any]]:
        r = self._repo.get(request_id)
        if r is None:
            return None
        p = r.profile
        sp = r.submit_payload or {}
        return {
            "request_id": r.request_id,
            "status": r.status,
            "queue_type": r.queue_type,
            "promoted": r.promoted,
            "enqueued_at_ms": r.enqueued_at_ms,
            "release_at_ms": r.release_at_ms,
            "reserved_cost": r.reserved_cost,
            "dispatch_trace": {
                "path_type": r.path_type,
                "entered_queue": r.entered_queue,
                "used_worker_queue": r.used_worker_queue,
                "dispatch_trigger_source": r.dispatch_trigger_source,
            },
            "exp_workload_class": sp.get("exp_workload_class"),
            "submit_time_ms": r.submit_time_ms,
            "deadline_at_ms": r.deadline_at_ms,
            "deadline_override_triggered": r.deadline_override_triggered,
            "profile": {
                "prompt_tokens": p.prompt_tokens,
                "size_bucket": p.size_bucket,
                "expected_output_tokens_p50": p.expected_output_tokens_p50,
                "expected_output_tokens_p90": p.expected_output_tokens_p90,
                "risk_score": p.risk_score,
            },
        }

    def _adaptive_metrics_payload(self) -> Dict[str, Any]:
        if not self._adaptive_enabled:
            return {"enabled": False}
        out = {"enabled": True}
        out.update(self._congestion_ctrl.to_metrics_dict())
        return out

    def _structure_metrics_payload(self) -> Optional[Dict[str, Any]]:
        if self._structure_ablation_mode is None:
            return None
        return {"mode": self._structure_ablation_mode}

    def metrics(self) -> Dict[str, Any]:
        now = self._now_ms()
        snap = self._metrics.snapshot(
            interactive_queue_size=self._queues.interactive_size(),
            heavy_queue_size=self._queues.heavy_size(),
            interactive_reserved_tokens=self._budget.interactive_current,
            heavy_reserved_tokens=self._budget.heavy_current,
            interactive_max_tokens=self._budget.interactive_max,
            heavy_max_tokens=self._budget.heavy_max,
            include_series=True,
            adaptive=self._adaptive_metrics_payload(),
            structure_ablation=self._structure_metrics_payload(),
            dispatch_diagnostics=self._dispatch_diag_payload(),
            tiered_scheduler=self._tiered_scheduler_metrics(now),
            completion_guarantee=self._completion_guarantee_metrics(now),
        )
        self._tc_metrics_overlay(snap)
        return snap

    def events_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self._events.recent(limit)
