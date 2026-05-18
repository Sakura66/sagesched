"""
拥塞估计与 adaptive 模式：根据 budget inflight / threshold 与可选 mock congestion_factor
在 free / moderate / congested 间切换；状态可观测、阈值可配置。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal

from app.scheduler.budget import DualTokenBudget
from app.scheduler.runtime_config import SchedulerRuntimeParams

CongestionLevel = Literal["free", "moderate", "congested"]
ProviderLevel = Literal["free", "mild", "congested"]


@dataclass
class AdaptiveModeParams:
    """某一模式下写入 budget + runtime 的字段。"""

    interactive_max: int | str
    heavy_max: int | str
    micro_delay_short_ms: int = 0
    micro_delay_medium_ms: int = 0
    micro_delay_long_ms: int = 0
    micro_delay_xlong_ms: int = 0
    heavy_reject_backoff_ms: int = 0
    zero_reserved_cost: bool = False


@dataclass
class CongestionControllerState:
    # 首帧 tick 之前：按 free 处理 submit（更接近低负载、减少无谓排队）
    current_level: CongestionLevel = "free"
    mode_switch_count: int = 0
    time_free_ms: int = 0
    time_moderate_ms: int = 0
    time_congested_ms: int = 0
    last_tick_ms: int = 0
    load_sum: float = 0.0
    load_samples: int = 0
    peak_load: float = 0.0
    last_load: float = 0.0
    last_provider_load: float = 0.0
    current_provider_level: str = ""


@dataclass
class CongestionController:
    """get_system_load / get_congestion_level + 模式时间统计。"""

    free_max_load: float = 0.5
    congested_min_load: float = 1.0
    blend_congestion_factor: float = 0.25
    congestion_factor_scale: float = 1.0
    threshold_tokens_override: int = 0
    # Provider-aware：mock 侧 inflight + congestion_factor（主导）
    provider_cf_weight: float = 0.35
    provider_req_weight: float = 0.15
    provider_free_max: float = 0.55
    provider_mild_max: float = 1.05
    provider_req_norm_divisor: float = 12.0

    free: AdaptiveModeParams = field(
        default_factory=lambda: AdaptiveModeParams(
            interactive_max="unlimited",
            heavy_max="unlimited",
            micro_delay_short_ms=0,
            micro_delay_medium_ms=0,
            micro_delay_long_ms=0,
            micro_delay_xlong_ms=0,
            heavy_reject_backoff_ms=0,
            zero_reserved_cost=True,
        )
    )
    moderate: AdaptiveModeParams = field(
        default_factory=lambda: AdaptiveModeParams(
            interactive_max=8000,
            heavy_max=16000,
            micro_delay_short_ms=0,
            micro_delay_medium_ms=0,
            micro_delay_long_ms=12,
            micro_delay_xlong_ms=32,
            heavy_reject_backoff_ms=0,
            zero_reserved_cost=False,
        )
    )
    congested: AdaptiveModeParams = field(
        default_factory=lambda: AdaptiveModeParams(
            interactive_max=3000,
            heavy_max=7000,
            micro_delay_short_ms=0,
            micro_delay_medium_ms=0,
            micro_delay_long_ms=28,
            micro_delay_xlong_ms=72,
            heavy_reject_backoff_ms=100,
            zero_reserved_cost=False,
        )
    )

    state: CongestionControllerState = field(default_factory=CongestionControllerState)

    def reset(self) -> None:
        self.state = CongestionControllerState()

    def configure_from_dict(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        if "free_max_load" in d:
            self.free_max_load = float(d["free_max_load"])
        if "congested_min_load" in d:
            self.congested_min_load = float(d["congested_min_load"])
        if "blend_congestion_factor" in d:
            self.blend_congestion_factor = float(d["blend_congestion_factor"])
        if "congestion_factor_scale" in d:
            self.congestion_factor_scale = float(d["congestion_factor_scale"])
        if "threshold_tokens_override" in d:
            self.threshold_tokens_override = int(d["threshold_tokens_override"])
        for k in (
            "provider_cf_weight",
            "provider_req_weight",
            "provider_free_max",
            "provider_mild_max",
            "provider_req_norm_divisor",
        ):
            if k in d:
                setattr(self, k, float(d[k]))
        if "free" in d and isinstance(d["free"], dict):
            self._merge_mode(self.free, d["free"])
        if "moderate" in d and isinstance(d["moderate"], dict):
            self._merge_mode(self.moderate, d["moderate"])
        if "congested" in d and isinstance(d["congested"], dict):
            self._merge_mode(self.congested, d["congested"])

    @staticmethod
    def _merge_mode(target: AdaptiveModeParams, src: Dict[str, Any]) -> None:
        for k, v in src.items():
            if hasattr(target, k):
                setattr(target, k, v)

    def params_for_level(self, level: CongestionLevel) -> AdaptiveModeParams:
        if level == "free":
            return self.free
        if level == "moderate":
            return self.moderate
        return self.congested

    def get_system_load(
        self,
        budget: DualTokenBudget,
        runtime: SchedulerRuntimeParams,
        last_congestion_factor: float,
    ) -> float:
        thr = int(self.threshold_tokens_override or runtime.mock.threshold_tokens)
        thr = max(1, thr)
        inflight = int(budget.interactive_current) + int(budget.heavy_current)
        budget_load = float(inflight) / float(thr)
        cf = max(0.0, float(last_congestion_factor) - 1.0) * float(
            self.congestion_factor_scale
        )
        w = max(0.0, min(1.0, float(self.blend_congestion_factor)))
        return (1.0 - w) * budget_load + w * cf

    @staticmethod
    def get_congestion_level(load: float, free_max: float, congested_min: float) -> CongestionLevel:
        if load < free_max:
            return "free"
        if load < congested_min:
            return "moderate"
        return "congested"

    def level_from_load(self, load: float) -> CongestionLevel:
        return self.get_congestion_level(load, self.free_max_load, self.congested_min_load)

    def get_provider_load(
        self,
        n_req: int,
        n_tok: int,
        congestion_factor: float,
        threshold_tokens: int,
    ) -> float:
        thr = max(1, int(threshold_tokens))
        tok_norm = float(n_tok) / float(thr)
        cf_excess = max(0.0, float(congestion_factor) - 1.0)
        wcf = max(0.0, min(1.0, float(self.provider_cf_weight)))
        wrq = max(0.0, min(1.0 - wcf, float(self.provider_req_weight)))
        wt = max(0.0, 1.0 - wcf - wrq)
        div = max(1.0, float(self.provider_req_norm_divisor))
        req_norm = min(1.0, float(n_req) / div)
        return wt * tok_norm + wcf * cf_excess + wrq * req_norm

    def get_congestion_level_from_provider(self, provider_load: float) -> ProviderLevel:
        if provider_load < float(self.provider_free_max):
            return "free"
        if provider_load < float(self.provider_mild_max):
            return "mild"
        return "congested"

    @staticmethod
    def map_provider_level_to_adaptive_mode(pl: ProviderLevel) -> CongestionLevel:
        if pl == "free":
            return "free"
        if pl == "mild":
            return "moderate"
        return "congested"

    def record_tick(self, now_ms: int, load: float, level: CongestionLevel) -> None:
        st = self.state
        if st.last_tick_ms > 0:
            dt = max(0, now_ms - st.last_tick_ms)
            prev = st.current_level
            if prev == "free":
                st.time_free_ms += dt
            elif prev == "moderate":
                st.time_moderate_ms += dt
            else:
                st.time_congested_ms += dt
            if prev != level:
                st.mode_switch_count += 1
        st.current_level = level
        st.last_tick_ms = now_ms
        st.last_load = load
        st.load_sum += load
        st.load_samples += 1
        st.peak_load = max(st.peak_load, load)

    def record_provider_tick(self, now_ms: int, provider_load: float, pl: ProviderLevel) -> None:
        st = self.state
        st.last_provider_load = provider_load
        st.current_provider_level = pl
        self.record_tick(
            now_ms,
            provider_load,
            self.map_provider_level_to_adaptive_mode(pl),
        )

    def avg_load(self) -> float:
        st = self.state
        if st.load_samples <= 0:
            return 0.0
        return st.load_sum / float(st.load_samples)

    def to_metrics_dict(self) -> Dict[str, Any]:
        st = self.state
        return {
            "current_mode": st.current_level,
            "mode_switch_count": st.mode_switch_count,
            "time_in_free_mode_ms": st.time_free_ms,
            "time_in_moderate_mode_ms": st.time_moderate_ms,
            "time_in_congested_mode_ms": st.time_congested_ms,
            "avg_load": round(self.avg_load(), 6),
            "peak_load": round(st.peak_load, 6),
            "last_load": round(st.last_load, 6),
            "last_provider_load": round(st.last_provider_load, 6),
            "current_provider_level": st.current_provider_level,
        }
