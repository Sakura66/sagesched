"""AcceptAll Scheduler - 永不拒绝、永不超时的调度器封装。"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


class RequestStatus(Enum):
    QUEUED = "queued"
    DISPATCHED = "dispatched"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ProxyRequest:
    """代理请求，包含调度所需的所有信息。"""
    request_id: str
    # 调度信息（来自预测）
    size_bucket: str
    risk_score: float
    expected_output_p50: int
    expected_output_p90: int
    predicted_cost: int
    confidence: float
    max_tokens: int  # 用户请求的 max_tokens，用于调度分类
    # 转发信息
    upstream_name: str
    method: str
    path: str
    headers: Dict[str, str]
    body: bytes
    # 状态
    status: RequestStatus = RequestStatus.QUEUED
    enqueued_at_ms: int = 0
    dispatched_at_ms: int = 0
    completed_at_ms: int = 0
    # 事件
    dispatch_event: asyncio.Event = field(default_factory=asyncio.Event)
    completion_event: asyncio.Event = field(default_factory=asyncio.Event)
    # 结果
    response: Optional[Any] = None
    error: Optional[str] = None

    def __post_init__(self):
        if self.enqueued_at_ms == 0:
            self.enqueued_at_ms = int(time.time() * 1000)


class AcceptAllScheduler:
    """
    永不拒绝、永不超时的调度器。

    实现：
    - 双队列（short / heavy）
    - 基于 size_bucket 分类
    - short 优先派发
    - 并发限制：限制同时在飞的请求数
    """

    # 分类阈值（基于预测输出 token 数）
    # expected_output_p50 > 256 tokens 视为 heavy
    # 这对应 benchmark 中的 long (512) 和 xlong (2000)
    # short (32) 和 medium (128) 进入 short_queue
    HEAVY_OUTPUT_TOKENS_THRESHOLD = 256

    def __init__(self, max_concurrent: int = 4, batch_window_ms: int = 100):
        """
        Args:
            max_concurrent: 最大并发数。设置较小的值可以展示调度效果。
            batch_window_ms: 批量调度窗口（毫秒）。请求入队后等待此时间再派发，
                            让更多请求积累，从而实现更有效的优先级调度。
                            设为 0 则立即派发（原有行为）。
        """
        self._short_queue: List[ProxyRequest] = []
        self._heavy_queue: List[ProxyRequest] = []
        self._inflight: Dict[str, ProxyRequest] = {}
        self._completed: Dict[str, ProxyRequest] = {}
        self._lock = asyncio.Lock()
        self._max_concurrent = max_concurrent
        self._batch_window_ms = batch_window_ms
        self._dispatch_event = asyncio.Event()
        self._slot_available = asyncio.Event()
        self._slot_available.set()  # 初始有槽位
        self._last_enqueue_time: int = 0  # 最后入队时间
        # 统计
        self._total_enqueued = 0
        self._total_dispatched = 0
        self._total_completed = 0

    def _is_heavy(self, req: ProxyRequest) -> bool:
        """判断是否进入 heavy 队列。

        使用 max_tokens（用户请求的最大输出 token 数）进行分类。
        这比使用 predictor 的预测值更可靠，因为：
        1. max_tokens 是用户明确指定的上限，代表请求的最坏情况
        2. predictor 的 P90 可能因历史数据不足而不准确
        3. 对于调度来说，保守估计（假设请求会用满 max_tokens）更安全

        阈值 256 tokens：
        - short (32) / medium (128) -> short_queue
        - long (512) / xlong (2000) -> heavy_queue
        """
        return req.max_tokens > self.HEAVY_OUTPUT_TOKENS_THRESHOLD

    async def enqueue(self, req: ProxyRequest) -> None:
        """入队：永远接受，不拒绝。"""
        async with self._lock:
            is_heavy = self._is_heavy(req)
            if is_heavy:
                self._heavy_queue.append(req)
            else:
                self._short_queue.append(req)
            self._total_enqueued += 1
            self._last_enqueue_time = int(time.time() * 1000)
            # 调试日志
            print(f"[ENQUEUE] {req.request_id[:8]} bucket={req.size_bucket} max_tokens={req.max_tokens} -> {'heavy' if is_heavy else 'short'}_queue (short={len(self._short_queue)}, heavy={len(self._heavy_queue)}, inflight={len(self._inflight)})")
            # 触发调度
            self._dispatch_event.set()

    async def get_next(self) -> Optional[ProxyRequest]:
        """获取下一个待派发的请求（short 优先，受并发限制）。"""
        async with self._lock:
            # 检查并发限制
            if len(self._inflight) >= self._max_concurrent:
                return None

            # Short 优先
            if self._short_queue:
                req = self._short_queue.pop(0)
                req.status = RequestStatus.DISPATCHED
                req.dispatched_at_ms = int(time.time() * 1000)
                self._inflight[req.request_id] = req
                self._total_dispatched += 1
                req.dispatch_event.set()
                queue_delay = req.dispatched_at_ms - req.enqueued_at_ms
                print(f"[DISPATCH] {req.request_id[:8]} from SHORT_QUEUE, queue_delay={queue_delay}ms (short={len(self._short_queue)}, heavy={len(self._heavy_queue)})")
                return req

            # 然后 Heavy
            if self._heavy_queue:
                req = self._heavy_queue.pop(0)
                req.status = RequestStatus.DISPATCHED
                req.dispatched_at_ms = int(time.time() * 1000)
                self._inflight[req.request_id] = req
                self._total_dispatched += 1
                req.dispatch_event.set()
                queue_delay = req.dispatched_at_ms - req.enqueued_at_ms
                print(f"[DISPATCH] {req.request_id[:8]} from HEAVY_QUEUE, queue_delay={queue_delay}ms (short={len(self._short_queue)}, heavy={len(self._heavy_queue)})")
                return req

            return None

    async def mark_completed(
        self,
        request_id: str,
        response: Any = None,
        error: Optional[str] = None,
    ) -> None:
        """标记请求完成，释放并发槽位。"""
        async with self._lock:
            if request_id not in self._inflight:
                return
            req = self._inflight.pop(request_id)
            req.completed_at_ms = int(time.time() * 1000)
            req.status = RequestStatus.COMPLETED if not error else RequestStatus.FAILED
            req.response = response
            req.error = error
            self._completed[request_id] = req
            self._total_completed += 1
            req.completion_event.set()
            # 槽位释放，触发调度
            self._dispatch_event.set()

    async def wait_for_dispatch(self, req: ProxyRequest) -> None:
        """等待请求被调度派发（无超时）。"""
        await req.dispatch_event.wait()

    async def wait_for_completion(self, req: ProxyRequest) -> None:
        """等待请求完成（无超时）。"""
        await req.completion_event.wait()

    def get_status(self, request_id: str) -> Optional[ProxyRequest]:
        """查询请求状态。"""
        if request_id in self._inflight:
            return self._inflight[request_id]
        if request_id in self._completed:
            return self._completed[request_id]
        # 在队列中查找
        for req in self._short_queue + self._heavy_queue:
            if req.request_id == request_id:
                return req
        return None

    def get_metrics(self) -> Dict[str, Any]:
        """获取调度器指标。"""
        return {
            "short_queue_length": len(self._short_queue),
            "heavy_queue_length": len(self._heavy_queue),
            "inflight_count": len(self._inflight),
            "total_enqueued": self._total_enqueued,
            "total_dispatched": self._total_dispatched,
            "total_completed": self._total_completed,
        }

    async def dispatch_loop(self, forward_fn) -> None:
        """调度循环：持续派发请求。

        实现批量调度窗口（batch_window_ms）：
        - 当有请求入队时，等待 batch_window_ms 让更多请求积累
        - 然后按优先级（short 优先）派发
        - 这样即使请求到达顺序不确定，也能实现有效的优先级调度
        """
        while True:
            # 等待有请求入队
            await self._dispatch_event.wait()
            self._dispatch_event.clear()

            # 批量调度窗口：等待更多请求积累
            if self._batch_window_ms > 0:
                await asyncio.sleep(self._batch_window_ms / 1000.0)
                # 清除在等待期间可能被设置的事件
                self._dispatch_event.clear()

            # 派发所有可派发的请求（按优先级：short 优先）
            while True:
                req = await self.get_next()
                if req is None:
                    break
                # 异步执行转发
                asyncio.create_task(self._execute_forward(req, forward_fn))

    async def _execute_forward(self, req: ProxyRequest, forward_fn) -> None:
        """执行转发并标记完成。"""
        try:
            response = await forward_fn(req)
            await self.mark_completed(req.request_id, response=response)
        except Exception as e:
            await self.mark_completed(req.request_id, error=str(e))


class FairQueueingScheduler:
    """
    Fair Queuing 调度器 - 公平性导向的调度策略。

    与 AcceptAllScheduler (Short-Priority) 的区别：
    - Short-Priority: 短请求优先，短队列总是先被派发
    - Fair Queuing: 轮询各队列，每个类别获得公平的发送机会

    实现：
    - 双队列（short / heavy）
    - Round-Robin 轮询派发
    - 每次派发时，交替从 short 和 heavy 队列中取请求
    - 如果某个队列为空，则跳过
    """

    HEAVY_OUTPUT_TOKENS_THRESHOLD = 256

    def __init__(self, max_concurrent: int = 4, batch_window_ms: int = 100):
        """
        Args:
            max_concurrent: 最大并发数
            batch_window_ms: 批量调度窗口（毫秒）
        """
        self._short_queue: List[ProxyRequest] = []
        self._heavy_queue: List[ProxyRequest] = []
        self._inflight: Dict[str, ProxyRequest] = {}
        self._completed: Dict[str, ProxyRequest] = {}
        self._lock = asyncio.Lock()
        self._max_concurrent = max_concurrent
        self._batch_window_ms = batch_window_ms
        self._dispatch_event = asyncio.Event()
        self._last_enqueue_time: int = 0
        # Round-Robin 状态：记录上次派发的队列
        # True = 上次从 short 派发，下次应从 heavy 派发
        self._last_dispatched_short: bool = False
        # 统计
        self._total_enqueued = 0
        self._total_dispatched = 0
        self._total_completed = 0
        self._short_dispatched = 0
        self._heavy_dispatched = 0

    def _is_heavy(self, req: ProxyRequest) -> bool:
        """判断是否进入 heavy 队列。"""
        return req.max_tokens > self.HEAVY_OUTPUT_TOKENS_THRESHOLD

    async def enqueue(self, req: ProxyRequest) -> None:
        """入队：永远接受，不拒绝。"""
        async with self._lock:
            is_heavy = self._is_heavy(req)
            if is_heavy:
                self._heavy_queue.append(req)
            else:
                self._short_queue.append(req)
            self._total_enqueued += 1
            self._last_enqueue_time = int(time.time() * 1000)
            print(f"[FQ-ENQUEUE] {req.request_id[:8]} bucket={req.size_bucket} max_tokens={req.max_tokens} -> {'heavy' if is_heavy else 'short'}_queue (short={len(self._short_queue)}, heavy={len(self._heavy_queue)}, inflight={len(self._inflight)})")
            self._dispatch_event.set()

    async def get_next(self) -> Optional[ProxyRequest]:
        """获取下一个待派发的请求（Round-Robin 轮询）。"""
        async with self._lock:
            if len(self._inflight) >= self._max_concurrent:
                return None

            # Round-Robin: 交替从两个队列取
            # 决定这次应该从哪个队列取
            should_try_heavy_first = self._last_dispatched_short

            # 尝试第一个队列
            if should_try_heavy_first:
                req = self._try_dispatch_from_heavy()
                if req:
                    return req
                # 第一个队列空，尝试第二个
                req = self._try_dispatch_from_short()
                if req:
                    return req
            else:
                req = self._try_dispatch_from_short()
                if req:
                    return req
                req = self._try_dispatch_from_heavy()
                if req:
                    return req

            return None

    def _try_dispatch_from_short(self) -> Optional[ProxyRequest]:
        """尝试从 short 队列派发（需在锁内调用）。"""
        if not self._short_queue:
            return None
        req = self._short_queue.pop(0)
        req.status = RequestStatus.DISPATCHED
        req.dispatched_at_ms = int(time.time() * 1000)
        self._inflight[req.request_id] = req
        self._total_dispatched += 1
        self._short_dispatched += 1
        self._last_dispatched_short = True
        req.dispatch_event.set()
        queue_delay = req.dispatched_at_ms - req.enqueued_at_ms
        print(f"[FQ-DISPATCH] {req.request_id[:8]} from SHORT_QUEUE, queue_delay={queue_delay}ms (short={len(self._short_queue)}, heavy={len(self._heavy_queue)}, ratio={self._short_dispatched}:{self._heavy_dispatched})")
        return req

    def _try_dispatch_from_heavy(self) -> Optional[ProxyRequest]:
        """尝试从 heavy 队列派发（需在锁内调用）。"""
        if not self._heavy_queue:
            return None
        req = self._heavy_queue.pop(0)
        req.status = RequestStatus.DISPATCHED
        req.dispatched_at_ms = int(time.time() * 1000)
        self._inflight[req.request_id] = req
        self._total_dispatched += 1
        self._heavy_dispatched += 1
        self._last_dispatched_short = False
        req.dispatch_event.set()
        queue_delay = req.dispatched_at_ms - req.enqueued_at_ms
        print(f"[FQ-DISPATCH] {req.request_id[:8]} from HEAVY_QUEUE, queue_delay={queue_delay}ms (short={len(self._short_queue)}, heavy={len(self._heavy_queue)}, ratio={self._short_dispatched}:{self._heavy_dispatched})")
        return req

    async def mark_completed(
        self,
        request_id: str,
        response: Any = None,
        error: Optional[str] = None,
    ) -> None:
        """标记请求完成，释放并发槽位。"""
        async with self._lock:
            if request_id not in self._inflight:
                return
            req = self._inflight.pop(request_id)
            req.completed_at_ms = int(time.time() * 1000)
            req.status = RequestStatus.COMPLETED if not error else RequestStatus.FAILED
            req.response = response
            req.error = error
            self._completed[request_id] = req
            self._total_completed += 1
            req.completion_event.set()
            self._dispatch_event.set()

    async def wait_for_dispatch(self, req: ProxyRequest) -> None:
        """等待请求被调度派发。"""
        await req.dispatch_event.wait()

    async def wait_for_completion(self, req: ProxyRequest) -> None:
        """等待请求完成。"""
        await req.completion_event.wait()

    def get_status(self, request_id: str) -> Optional[ProxyRequest]:
        """查询请求状态。"""
        if request_id in self._inflight:
            return self._inflight[request_id]
        if request_id in self._completed:
            return self._completed[request_id]
        for req in self._short_queue + self._heavy_queue:
            if req.request_id == request_id:
                return req
        return None

    def get_metrics(self) -> Dict[str, Any]:
        """获取调度器指标。"""
        return {
            "scheduler_type": "fair_queueing",
            "short_queue_length": len(self._short_queue),
            "heavy_queue_length": len(self._heavy_queue),
            "inflight_count": len(self._inflight),
            "total_enqueued": self._total_enqueued,
            "total_dispatched": self._total_dispatched,
            "total_completed": self._total_completed,
            "short_dispatched": self._short_dispatched,
            "heavy_dispatched": self._heavy_dispatched,
            "dispatch_ratio": f"{self._short_dispatched}:{self._heavy_dispatched}",
        }

    async def dispatch_loop(self, forward_fn) -> None:
        """调度循环：Round-Robin 派发请求。"""
        while True:
            await self._dispatch_event.wait()
            self._dispatch_event.clear()

            if self._batch_window_ms > 0:
                await asyncio.sleep(self._batch_window_ms / 1000.0)
                self._dispatch_event.clear()

            while True:
                req = await self.get_next()
                if req is None:
                    break
                asyncio.create_task(self._execute_forward(req, forward_fn))

    async def _execute_forward(self, req: ProxyRequest, forward_fn) -> None:
        """执行转发并标记完成。"""
        try:
            response = await forward_fn(req)
            await self.mark_completed(req.request_id, response=response)
        except Exception as e:
            await self.mark_completed(req.request_id, error=str(e))
