"""
追加式调度事件，供观测与后续分析。
类型：enqueued, delayed, dispatched, completed, failed, promoted, rejected
"""

from __future__ import annotations

import time
from typing import Any, Dict, List


class EventStore:
    def __init__(self, max_keep: int = 100_000) -> None:
        self._events: List[Dict[str, Any]] = []
        self._max = max_keep

    def append(
        self,
        event_type: str,
        request_id: str,
        *,
        detail: Dict[str, Any] | None = None,
    ) -> None:
        ev: Dict[str, Any] = {
            "ts_ms": int(time.time() * 1000),
            "type": event_type,
            "request_id": request_id,
        }
        if detail:
            ev["detail"] = detail
        self._events.append(ev)
        if len(self._events) > self._max:
            self._events = self._events[-self._max :]

    def recent(self, limit: int = 200) -> List[Dict[str, Any]]:
        return list(self._events[-limit:])

    def clear(self) -> None:
        self._events.clear()
