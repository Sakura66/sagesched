"""request_id -> ScheduledRequest 内存索引。"""

from __future__ import annotations

from typing import Dict, List, Optional

from app.scheduler.models import ScheduledRequest


class RequestRepository:
    def __init__(self) -> None:
        self._by_id: Dict[str, ScheduledRequest] = {}

    def put(self, req: ScheduledRequest) -> None:
        self._by_id[req.request_id] = req

    def get(self, request_id: str) -> Optional[ScheduledRequest]:
        return self._by_id.get(request_id)

    def clear(self) -> None:
        self._by_id.clear()

    def all_values(self) -> List[ScheduledRequest]:
        return list(self._by_id.values())
