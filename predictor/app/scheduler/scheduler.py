"""
最小双队列调度器：interactive / heavy，inflight token 预算，微延迟与饥饿提升。
与回放模拟器配合：模拟器负责「并发槽位」与真实完成事件，调度器只产出派发顺序与准入。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from app.scheduler.policies import (
    DEFAULT_POLICY,
    SchedulerPolicy,
    compute_adaptive_budget,
    is_heavy_profile,
    micro_delay_ms_for_heavy,
    token_cost_for_budget,
    token_cost_for_budget_v2,
)

logger = logging.getLogger(__name__)


@dataclass
class RequestProfile:
    """调度器输入：predictor 结果 + 请求元数据。"""

    request_id: str
    prompt_tokens: int
    max_tokens: int
    size_bucket: str
    expected_output_tokens_p50: int
    expected_output_tokens_p90: int
    risk_score: float
    prompt: str = ""
    confidence_score: float = 1.0
    fallback_level: str = "tenant_neighbors"
    predicted_cost_p50: float = 0.0
    predicted_cost_p90: float = 0.0
    predicted_cost_p95: float = 0.0
    use_predictor_v2_cost: bool = False

    def token_cost(self, policy: SchedulerPolicy = DEFAULT_POLICY) -> int:
        if self.use_predictor_v2_cost:
            return token_cost_for_budget_v2(
                self.expected_output_tokens_p90,
                self.expected_output_tokens_p50,
                confidence_score=self.confidence_score,
                fallback_level=self.fallback_level,
                policy=policy,
            )
        return token_cost_for_budget(
            self.expected_output_tokens_p90,
            self.expected_output_tokens_p50,
            policy=policy,
        )


@dataclass
class _Queued:
    profile: RequestProfile
    enqueued_at_ms: int
    available_at_ms: int


class TwoQueueScheduler:
    """
    - enqueue: 根据 bucket/risk 进入 interactive 或 heavy；heavy 带 micro-delay。
    - tick: 更新虚拟时间并做饥饿提升（heavy → interactive 队首）。
    - set_resources: 模拟器告知当前空闲槽位数与已占用 inflight tokens。
    - get_dispatchable_requests: 在预算与槽位允许下，优先派发 interactive，再派发 heavy。
    """

    def __init__(
        self,
        policy: SchedulerPolicy = DEFAULT_POLICY,
        *,
        concurrency: int = 8,
        model_p90: float = 0.0,
    ) -> None:
        self._policy = policy
        self._now_ms: int = 0
        self._interactive: List[_Queued] = []
        self._heavy: List[_Queued] = []
        self._free_slots: int = 0
        self._inflight_tokens: int = 0
        self._concurrency = concurrency
        self._token_budget = compute_adaptive_budget(
            concurrency, model_p90, policy=policy,
        )
        logger.info(
            "TwoQueueScheduler: concurrency=%d model_p90=%.0f token_budget=%d",
            concurrency, model_p90, self._token_budget,
        )

    @property
    def now_ms(self) -> int:
        return self._now_ms

    def set_resources(self, free_slots: int, inflight_tokens: int) -> None:
        """由模拟器在每个决策点设置：当前可接受的新并发数、已在途 token 估计。"""
        self._free_slots = max(0, int(free_slots))
        self._inflight_tokens = max(0, int(inflight_tokens))

    def enqueue(self, request: RequestProfile, now_ms: Optional[int] = None) -> None:
        t = self._now_ms if now_ms is None else int(now_ms)
        heavy = is_heavy_profile(
            request.size_bucket, request.risk_score, policy=self._policy
        )
        if heavy:
            delay = micro_delay_ms_for_heavy(request.request_id, policy=self._policy)
            avail = t + delay
            self._heavy.append(_Queued(request, enqueued_at_ms=t, available_at_ms=avail))
            logger.debug(
                "enqueue heavy id=%s available_at=%s delay=%s",
                request.request_id,
                avail,
                delay,
            )
        else:
            self._interactive.append(
                _Queued(request, enqueued_at_ms=t, available_at_ms=t)
            )

    def tick(self, now_ms: int) -> None:
        """推进时钟；处理饥饿：过久的 heavy 提升为 interactive（追加到 interactive 左侧优先）。"""
        self._now_ms = int(now_ms)
        promoted: List[_Queued] = []
        remain: List[_Queued] = []
        for q in self._heavy:
            if self._now_ms - q.enqueued_at_ms >= self._policy.starve_after_ms:
                promoted.append(q)
            else:
                remain.append(q)
        self._heavy = remain
        # 饥饿任务立即视为可派发（取消 micro-delay 等待）
        for q in promoted:
            q.available_at_ms = self._now_ms
            self._interactive.insert(0, q)
            logger.debug("starvation promote id=%s", q.profile.request_id)

    def get_dispatchable_requests(self) -> List[RequestProfile]:
        """
        依据 set_resources 的 free_slots / 外部 inflight，取出一批可立即派发的请求。
        调用后从队列移除；模拟器应在真正启动任务后累加 inflight、占用槽位。
        """
        out: List[RequestProfile] = []
        slots = self._free_slots
        tok = self._inflight_tokens
        cap = self._token_budget
        now = self._now_ms

        def try_take_from(lst: List[_Queued]) -> bool:
            nonlocal slots, tok
            for idx, q in enumerate(lst):
                if q.available_at_ms > now:
                    continue
                cost = q.profile.token_cost(self._policy)
                if tok + cost > cap:
                    continue
                chosen = lst.pop(idx)
                out.append(chosen.profile)
                slots -= 1
                tok += cost
                return True
            return False

        while slots > 0:
            progressed = False
            while slots > 0 and try_take_from(self._interactive):
                progressed = True
            if slots <= 0:
                break
            if try_take_from(self._heavy):
                progressed = True
            if not progressed:
                break
        return out
