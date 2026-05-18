"""
Overload Controller — admission gate for heavy requests.

Computes an overload_score from provider load, queue pressure, and recent
tail latency.  Based on configurable thresholds the controller decides to
admit / defer / reject each heavy request (short requests always pass).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

Action = Literal["admit", "defer", "reject"]

SLO_DEADLINE_MS: Dict[str, int] = {
    "short": 2_000,
    "medium": 5_000,
    "long": 15_000,
    "xlong": 60_000,
}

BUCKET_SEVERITY: Dict[str, int] = {"medium": 0, "long": 1, "xlong": 2}

# How bucket labels map to the defer/reject severity ladder (see decide()).
# - ladder: default cost-aware policy (xlong bears most pressure; medium lightest among heavy).
# - uniform_mild / uniform_harsh: class-agnostic severity for all non-short buckets (ablations).
# - reverse: inverted ladder (stress contrast—protects xlong last under the same thresholds).
BUCKET_POLICY_LADDER = "ladder"
BUCKET_POLICY_UNIFORM_MILD = "uniform_mild"
BUCKET_POLICY_UNIFORM_HARSH = "uniform_harsh"
BUCKET_POLICY_REVERSE = "reverse"


@dataclass
class OverloadConfig:
    enabled: bool = False
    bucket_policy: str = BUCKET_POLICY_LADDER
    w_provider_load: float = 0.4
    w_queue_pressure: float = 0.3
    w_tail_latency: float = 0.3
    t1_defer: float = 0.45
    t2_reject_xlong: float = 0.65
    t3_reject_long: float = 0.80
    defer_backoff_ms: int = 300
    queue_age_norm_ms: float = 10_000.0
    tail_latency_norm_ms: float = 30_000.0


@dataclass
class OverloadSignals:
    provider_load: float = 0.0
    heavy_queue_len: int = 0
    heavy_queue_age_p95_ms: float = 0.0
    recent_global_p95_ms: float = 0.0


class OverloadController:
    def __init__(self) -> None:
        self.cfg = OverloadConfig()
        self._score_series: List[Dict[str, Any]] = []
        self._action_counts: Dict[str, int] = {"admit": 0, "defer": 0, "reject": 0}
        self._action_by_bucket: Dict[str, Dict[str, int]] = {}
        self._last_score: float = 0.0

    def reset(self) -> None:
        self._score_series = []
        self._action_counts = {"admit": 0, "defer": 0, "reject": 0}
        self._action_by_bucket = {}
        self._last_score = 0.0

    def configure(self, d: Dict[str, Any]) -> None:
        for k, v in d.items():
            if hasattr(self.cfg, k):
                if k == "enabled":
                    self.cfg.enabled = bool(v)
                elif k in ("defer_backoff_ms",):
                    setattr(self.cfg, k, int(v))
                elif k == "bucket_policy":
                    setattr(self.cfg, k, str(v))
                else:
                    setattr(self.cfg, k, float(v))

    def compute_score(self, sig: OverloadSignals) -> float:
        norm_load = min(1.0, max(0.0, sig.provider_load))
        norm_queue = min(1.0, sig.heavy_queue_age_p95_ms / max(1.0, self.cfg.queue_age_norm_ms))
        norm_tail = min(1.0, sig.recent_global_p95_ms / max(1.0, self.cfg.tail_latency_norm_ms))
        return (
            self.cfg.w_provider_load * norm_load
            + self.cfg.w_queue_pressure * norm_queue
            + self.cfg.w_tail_latency * norm_tail
        )

    def decide(
        self,
        bucket: str,
        sig: OverloadSignals,
        ts_ms: int,
        *,
        uniform_overload_severity: Optional[int] = None,
    ) -> tuple[Action, float]:
        if bucket == "short":
            return "admit", 0.0
        if not self.cfg.enabled:
            return "admit", 0.0

        score = self.compute_score(sig)
        self._last_score = score

        if len(self._score_series) < 500:
            self._score_series.append({"ts_ms": ts_ms, "score": round(score, 6)})

        if uniform_overload_severity is not None:
            severity = max(0, min(2, int(uniform_overload_severity)))
        else:
            pol = str(self.cfg.bucket_policy or BUCKET_POLICY_LADDER).lower()
            if pol == BUCKET_POLICY_UNIFORM_MILD:
                severity = 1 if bucket in ("medium", "long", "xlong") else 0
            elif pol == BUCKET_POLICY_UNIFORM_HARSH:
                severity = 2 if bucket in ("medium", "long", "xlong") else 0
            elif pol == BUCKET_POLICY_REVERSE:
                severity = {"medium": 2, "long": 1, "xlong": 0}.get(bucket, 0)
            else:
                severity = BUCKET_SEVERITY.get(bucket, 0)
        action: Action = "admit"

        if score >= self.cfg.t3_reject_long and severity >= 1:
            action = "reject"
        elif score >= self.cfg.t2_reject_xlong and severity >= 2:
            action = "reject"
        elif score >= self.cfg.t1_defer and severity >= 1:
            action = "defer"

        self._action_counts[action] = self._action_counts.get(action, 0) + 1
        bk_counts = self._action_by_bucket.setdefault(bucket, {"admit": 0, "defer": 0, "reject": 0})
        bk_counts[action] = bk_counts.get(action, 0) + 1

        return action, score

    def metrics_snapshot(self) -> Dict[str, Any]:
        return {
            "enabled": self.cfg.enabled,
            "last_score": round(self._last_score, 6),
            "action_counts": dict(self._action_counts),
            "action_by_bucket": {k: dict(v) for k, v in self._action_by_bucket.items()},
            "score_over_time": list(self._score_series),
            "config": {
                "bucket_policy": self.cfg.bucket_policy,
                "t1_defer": self.cfg.t1_defer,
                "t2_reject_xlong": self.cfg.t2_reject_xlong,
                "t3_reject_long": self.cfg.t3_reject_long,
                "w_provider_load": self.cfg.w_provider_load,
                "w_queue_pressure": self.cfg.w_queue_pressure,
                "w_tail_latency": self.cfg.w_tail_latency,
            },
        }
