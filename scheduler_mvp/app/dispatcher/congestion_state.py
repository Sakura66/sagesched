"""Mock 并发拥塞统计：进入/离开 complete 时更新，供 congestion_factor 使用。"""

from __future__ import annotations

import asyncio


class CongestionState:
    def __init__(self) -> None:
        self._inflight_requests = 0
        self._inflight_load_tokens = 0
        self._lock = asyncio.Lock()

    def reset(self) -> None:
        self._inflight_requests = 0
        self._inflight_load_tokens = 0

    async def enter(self, load_tokens: int) -> None:
        async with self._lock:
            self._inflight_requests += 1
            self._inflight_load_tokens += max(0, int(load_tokens))

    async def exit(self, load_tokens: int) -> None:
        async with self._lock:
            self._inflight_requests = max(0, self._inflight_requests - 1)
            lt = max(0, int(load_tokens))
            self._inflight_load_tokens = max(0, self._inflight_load_tokens - lt)

    async def snapshot(self) -> tuple[int, int]:
        async with self._lock:
            return self._inflight_requests, self._inflight_load_tokens
