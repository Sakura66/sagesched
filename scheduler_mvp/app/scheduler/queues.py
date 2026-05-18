"""
双队列：interactive + heavy 分层（medium / long / xlong）。
promoted 请求仍保留在各自 deque 中，由 engine 按策略挑选。
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Deque, Iterator, List, Optional

from app.scheduler.models import ScheduledRequest


def heavy_tier_from_bucket(bucket: str) -> str:
    if bucket in ("medium", "long", "xlong"):
        return bucket
    return "medium"


def _build_wrr_pattern(w_medium: float, w_long: float, w_xlong: float, slots: int = 10) -> List[int]:
    """返回长度为 slots 的 tier 索引序列：0=medium, 1=long, 2=xlong。"""
    t = w_medium + w_long + w_xlong
    if t <= 0:
        return [0, 0, 0, 0, 0, 1, 1, 1, 2, 2][:slots]
    nm = min(slots, max(0, int(round(slots * w_medium / t))))
    nl = min(slots - nm, max(0, int(round(slots * w_long / t))))
    nx = max(0, slots - nm - nl)
    pat = [0] * nm + [1] * nl + [2] * nx
    while len(pat) < slots:
        pat.append(0)
    return pat[:slots]


class DualQueues:
    def __init__(self) -> None:
        self.interactive: Deque[ScheduledRequest] = deque()
        self.heavy_medium: Deque[ScheduledRequest] = deque()
        self.heavy_long: Deque[ScheduledRequest] = deque()
        self.heavy_xlong: Deque[ScheduledRequest] = deque()

    @property
    def heavy(self) -> List[ScheduledRequest]:
        """只读合并视图（兼容旧逻辑）。"""
        return (
            list(self.heavy_medium) + list(self.heavy_long) + list(self.heavy_xlong)
        )

    def _heavy_deque_for_tier(self, tier: str) -> Deque[ScheduledRequest]:
        if tier == "long":
            return self.heavy_long
        if tier == "xlong":
            return self.heavy_xlong
        return self.heavy_medium

    def enqueue(self, req: ScheduledRequest) -> None:
        if req.queue_type == "interactive":
            self.interactive.append(req)
            return
        tier = heavy_tier_from_bucket(req.profile.size_bucket)
        self._heavy_deque_for_tier(tier).append(req)

    def interactive_size(self) -> int:
        return len(self.interactive)

    def heavy_size(self) -> int:
        return len(self.heavy_medium) + len(self.heavy_long) + len(self.heavy_xlong)

    def queue_lengths_by_heavy_tier(self) -> dict[str, int]:
        return {
            "medium": len(self.heavy_medium),
            "long": len(self.heavy_long),
            "xlong": len(self.heavy_xlong),
        }

    def remove_from_heavy(self, request_id: str) -> Optional[ScheduledRequest]:
        for q in (self.heavy_medium, self.heavy_long, self.heavy_xlong):
            for i, r in enumerate(q):
                if r.request_id == request_id:
                    del q[i]
                    return r
        return None

    def remove_from_interactive(self, request_id: str) -> Optional[ScheduledRequest]:
        for i, r in enumerate(self.interactive):
            if r.request_id == request_id:
                del self.interactive[i]
                return r
        return None

    def iter_interactive_ready(self, now_ms: int) -> Iterator[ScheduledRequest]:
        for r in self.interactive:
            if r.status == "queued" and r.release_at_ms <= now_ms:
                yield r

    def _ready_promoted_heavy(self, now_ms: int) -> List[ScheduledRequest]:
        out: List[ScheduledRequest] = []
        for q in (self.heavy_medium, self.heavy_long, self.heavy_xlong):
            for r in q:
                if r.status == "queued" and r.release_at_ms <= now_ms and r.promoted:
                    out.append(r)
        out.sort(key=lambda x: x.enqueued_at_ms)
        return out

    def _ready_non_promoted_lists(self, now_ms: int) -> tuple[list, list, list]:
        med, lon, xl = [], [], []
        for r in self.heavy_medium:
            if r.status == "queued" and r.release_at_ms <= now_ms and not r.promoted:
                med.append(r)
        for r in self.heavy_long:
            if r.status == "queued" and r.release_at_ms <= now_ms and not r.promoted:
                lon.append(r)
        for r in self.heavy_xlong:
            if r.status == "queued" and r.release_at_ms <= now_ms and not r.promoted:
                xl.append(r)
        return med, lon, xl

    def iter_heavy_dispatch_order(
        self,
        now_ms: int,
        *,
        tiered_enabled: bool = True,
        mode: str = "wrr",
        w_medium: float = 0.5,
        w_long: float = 0.3,
        w_xlong: float = 0.2,
        priority_key: Optional[Callable[[ScheduledRequest], float]] = None,
    ) -> Iterator[ScheduledRequest]:
        if not tiered_enabled:
            ready: List[ScheduledRequest] = []
            for r in self.heavy:
                if r.status == "queued" and r.release_at_ms <= now_ms:
                    ready.append(r)
            prom = [r for r in ready if r.promoted]
            rest = [r for r in ready if not r.promoted]
            prom.sort(key=lambda x: x.enqueued_at_ms)
            rest.sort(key=lambda x: x.enqueued_at_ms)
            for r in prom + rest:
                yield r
            return

        for r in self._ready_promoted_heavy(now_ms):
            yield r

        med, lon, xl = self._ready_non_promoted_lists(now_ms)
        if mode == "priority":
            for r in med:
                yield r
            for r in lon:
                yield r
            for r in xl:
                yield r
            return

        if mode == "urgency_priority":
            merged = med + lon + xl
            if priority_key is not None:
                merged.sort(key=lambda r: (-priority_key(r), r.enqueued_at_ms))
            else:
                merged.sort(key=lambda r: r.enqueued_at_ms)
            for r in merged:
                yield r
            return

        pattern = _build_wrr_pattern(w_medium, w_long, w_xlong, 10)
        mi = li = xi = 0
        pi = 0
        max_iter = (len(med) + len(lon) + len(xl)) * 20 + 100
        it = 0
        while (mi < len(med) or li < len(lon) or xi < len(xl)) and it < max_iter:
            it += 1
            tier = pattern[pi % len(pattern)]
            pi += 1
            if tier == 0 and mi < len(med):
                yield med[mi]
                mi += 1
            elif tier == 1 and li < len(lon):
                yield lon[li]
                li += 1
            elif tier == 2 and xi < len(xl):
                yield xl[xi]
                xi += 1
            else:
                if mi < len(med):
                    yield med[mi]
                    mi += 1
                elif li < len(lon):
                    yield lon[li]
                    li += 1
                elif xi < len(xl):
                    yield xl[xi]
                    xi += 1
                else:
                    break

    def iter_dispatch_order(self, now_ms: int, **heavy_kw: object) -> Iterator[ScheduledRequest]:
        """兼容旧逻辑：先 interactive 就绪，再 heavy 派发序。"""
        for r in self.iter_interactive_ready(now_ms):
            yield r
        for r in self.iter_heavy_dispatch_order(now_ms, **heavy_kw):
            yield r
