"""
自适应拥塞控制器：基于延迟信号的 AIMD 并发窗口管理。

类似 TCP Vegas —— 用延迟而非丢包作为拥塞信号：
- actual_latency / predicted_latency < healthy_threshold → 放行，窗口 +1
- actual_latency / predicted_latency > congested_threshold → 拥塞，窗口 ÷2
- 中间区域 → 保持不变

预测器提供 "这个请求正常情况下应该多久返回"，
拥塞控制器比较实际延迟和预测，判断是否拥塞。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque

logger = logging.getLogger(__name__)


@dataclass
class CongestionConfig:
    """拥塞控制参数。"""

    # 初始并发窗口
    initial_window: int = 16

    # 窗口范围
    min_window: int = 1
    max_window: int = 200

    # 延迟比 (actual / predicted) 阈值
    healthy_ratio: float = 1.5     # 低于此值 → 健康，可以扩窗
    congested_ratio: float = 3.0   # 高于此值 → 拥塞，必须缩窗

    # AIMD 参数
    additive_increase: int = 1     # 健康时窗口 +1
    multiplicative_decrease: float = 0.5  # 拥塞时窗口 ×0.5

    # 滑动窗口：用最近 N 个请求的延迟比计算拥塞信号
    observation_window: int = 20

    # 冷启动：前 N 个请求不做拥塞判断（学习基线）
    warmup_count: int = 5

    # 快速恢复：连续 N 个健康请求后加速扩窗
    fast_recovery_streak: int = 10
    fast_recovery_increase: int = 3


DEFAULT_CONGESTION_CONFIG = CongestionConfig()


@dataclass
class _Observation:
    """单次请求的观测数据。"""
    actual_latency_ms: float
    predicted_latency_ms: float
    ratio: float
    timestamp: float


class CongestionController:
    """
    自适应并发窗口管理器。

    用法::

        controller = CongestionController()

        # 发请求前检查
        if controller.can_send():
            controller.on_send()
            response = await call_llm(...)
            controller.on_response(actual_latency_ms, predicted_latency_ms)
        else:
            # 等一下再发
            await asyncio.sleep(0.1)
    """

    def __init__(self, config: CongestionConfig = DEFAULT_CONGESTION_CONFIG) -> None:
        self._config = config
        self._lock = threading.Lock()

        # 当前并发窗口
        self._window = config.initial_window
        # 当前在途请求数
        self._inflight = 0
        # 总请求计数
        self._total_requests = 0
        # 连续健康计数
        self._healthy_streak = 0

        # 最近观测
        self._observations: Deque[_Observation] = deque(maxlen=config.observation_window)

        # 状态
        self._state: str = "warmup"  # warmup → healthy → congested

        logger.info(
            "CongestionController: initial_window=%d, healthy_ratio=%.1f, congested_ratio=%.1f",
            config.initial_window, config.healthy_ratio, config.congested_ratio,
        )

    @property
    def window(self) -> int:
        with self._lock:
            return self._window

    @property
    def inflight(self) -> int:
        with self._lock:
            return self._inflight

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def can_send(self) -> bool:
        """当前是否可以发送新请求。"""
        with self._lock:
            return self._inflight < self._window

    def on_send(self) -> None:
        """请求发出时调用。"""
        with self._lock:
            self._inflight += 1
            self._total_requests += 1

    def on_response(
        self,
        actual_latency_ms: float,
        predicted_latency_ms: float,
    ) -> None:
        """
        请求返回时调用。根据延迟比调整窗口。

        Args:
            actual_latency_ms: 实际延迟
            predicted_latency_ms: 预测器给出的预期延迟（正常情况下的延迟）
        """
        with self._lock:
            self._inflight = max(0, self._inflight - 1)

            # 计算延迟比
            predicted = max(predicted_latency_ms, 100.0)  # 防除 0
            ratio = actual_latency_ms / predicted

            obs = _Observation(
                actual_latency_ms=actual_latency_ms,
                predicted_latency_ms=predicted,
                ratio=ratio,
                timestamp=time.time(),
            )
            self._observations.append(obs)

            # 冷启动阶段不调整
            if self._total_requests < self._config.warmup_count:
                self._state = "warmup"
                return

            self._adjust_window(ratio)

    def on_error(self) -> None:
        """请求失败（超时/5xx）时调用 —— 视为拥塞信号。"""
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            self._healthy_streak = 0
            old = self._window
            self._window = max(
                self._config.min_window,
                int(self._window * self._config.multiplicative_decrease),
            )
            self._state = "congested"
            logger.info(
                "CongestionController: error → window %d→%d state=congested",
                old, self._window,
            )

    def _adjust_window(self, ratio: float) -> None:
        """根据延迟比调整窗口（已持有 lock）。"""
        cfg = self._config
        old_window = self._window

        if ratio < cfg.healthy_ratio:
            # 健康：扩窗
            self._healthy_streak += 1
            if self._healthy_streak >= cfg.fast_recovery_streak:
                # 快速恢复
                self._window = min(
                    cfg.max_window,
                    self._window + cfg.fast_recovery_increase,
                )
            else:
                self._window = min(
                    cfg.max_window,
                    self._window + cfg.additive_increase,
                )
            self._state = "healthy"

        elif ratio > cfg.congested_ratio:
            # 拥塞：缩窗
            self._healthy_streak = 0
            self._window = max(
                cfg.min_window,
                int(self._window * cfg.multiplicative_decrease),
            )
            self._state = "congested"
            logger.info(
                "CongestionController: congested (ratio=%.2f) → window %d→%d",
                ratio, old_window, self._window,
            )

        else:
            # 中间区域：保持
            self._healthy_streak = 0
            self._state = "stable"

    def stats(self) -> dict[str, Any]:
        """返回当前状态快照。"""
        with self._lock:
            recent_ratios = [o.ratio for o in self._observations]
            avg_ratio = sum(recent_ratios) / len(recent_ratios) if recent_ratios else 0
            return {
                "window": self._window,
                "inflight": self._inflight,
                "state": self._state,
                "total_requests": self._total_requests,
                "healthy_streak": self._healthy_streak,
                "avg_latency_ratio": round(avg_ratio, 3),
                "recent_observations": len(self._observations),
            }
