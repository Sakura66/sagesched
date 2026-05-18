"""
执行单次 dispatch：调用 provider，完成后释放预算并写事件/指标。
"""

from __future__ import annotations

import logging
import time
from typing import Awaitable, Callable, Optional

from app.dispatcher.provider_client import MockProviderClient
from app.metrics.collector import MetricsCollector
from app.scheduler.budget import DualTokenBudget
from app.scheduler.models import ScheduledRequest
from app.storage.event_store import EventStore

logger = logging.getLogger(__name__)


class DispatchWorker:
    def __init__(
        self,
        budget: DualTokenBudget,
        events: EventStore,
        metrics: MetricsCollector,
        provider: MockProviderClient,
        on_after_budget_release: Optional[Callable[[], Awaitable[None]]] = None,
        on_task_complete: Optional[Callable[[ScheduledRequest], Awaitable[None]]] = None,
    ) -> None:
        self._budget = budget
        self._events = events
        self._metrics = metrics
        self._provider = provider
        self._on_after_budget_release = on_after_budget_release
        self._on_task_complete = on_task_complete

    async def run(self, sched: ScheduledRequest) -> None:
        cost = sched.reserved_cost
        try:
            result = await self._provider.complete(sched)
            sched.status = "completed"
            end_ms = int(time.time() * 1000)
            comp_detail: dict = {"result": result}
            if sched.predicted_cost > 0 and sched.submit_time_ms > 0:
                resp_ms = max(1, end_ms - sched.submit_time_ms)
                comp_detail["response_time_ms"] = resp_ms
                comp_detail["predicted_cost"] = sched.predicted_cost
                comp_detail["final_slowdown"] = round(
                    float(resp_ms) / float(max(1, sched.predicted_cost)), 6
                )
            self._events.append(
                "completed",
                sched.request_id,
                detail=comp_detail,
            )
            self._metrics.completed_total += 1
            if sched.deadline_at_ms > 0:
                if end_ms > sched.deadline_at_ms:
                    self._metrics.record_timeout_count_bucket(sched.profile.size_bucket)
                    self._metrics.record_deadline_violation()
        except Exception as e:
            logger.exception("dispatch failed id=%s", sched.request_id)
            sched.status = "failed"
            self._events.append(
                "failed",
                sched.request_id,
                detail={"error": str(e)},
            )
            self._metrics.failed_total += 1
        finally:
            if not sched.skip_budget_release:
                if sched.budget_pool == "interactive":
                    self._budget.release_interactive(cost)
                else:
                    bk = sched.profile.size_bucket
                    self._budget.release_heavy(cost, bk)
            if self._on_after_budget_release is not None:
                await self._on_after_budget_release()
            if self._on_task_complete is not None:
                await self._on_task_complete(sched)
