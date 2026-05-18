"""
拥塞敏感 Mock LLM：final_latency = base_per_token_ms * p50 * congestion_factor + jitter，
congestion_factor 随 inflight_tokens（及可选 inflight_requests）放大。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import time
from typing import Any, Dict, List

from app.dispatcher.congestion_state import CongestionState
from app.scheduler.models import ScheduledRequest
from app.scheduler.runtime_config import MockCongestionConfig, SchedulerRuntimeParams, det_int

logger = logging.getLogger(__name__)

_DIAG_CAP = 100_000


class MockProviderClient:
    def __init__(
        self,
        congestion: CongestionState,
        runtime: SchedulerRuntimeParams,
    ) -> None:
        self._congestion = congestion
        self._runtime = runtime
        self._last_congestion_factor: float = 1.0
        self._ts_samples: List[Dict[str, Any]] = []
        self._cf_series: List[Dict[str, Any]] = []
        self._inflight_series: List[Dict[str, Any]] = []

    def set_runtime(self, runtime: SchedulerRuntimeParams) -> None:
        self._runtime = runtime

    def _cfg(self) -> MockCongestionConfig:
        return self._runtime.mock

    def clear_diagnostics(self) -> None:
        self._ts_samples.clear()
        self._cf_series.clear()
        self._inflight_series.clear()
        self._last_congestion_factor = 1.0

    def get_last_congestion_factor(self) -> float:
        return float(self._last_congestion_factor)

    def _effective_work_p50(self, sched: ScheduledRequest) -> int:
        sw = int(getattr(sched, "sim_workload_p50", 0) or 0)
        if sw > 0:
            return max(1, sw)
        return max(1, int(sched.profile.expected_output_tokens_p50))

    def congestion_load_units(self, sched: ScheduledRequest) -> int:
        p = sched.profile
        out = self._effective_work_p50(sched)
        return max(1, int(p.prompt_tokens) + out)

    def _jitter(self, rid: str) -> float:
        cfg = self._cfg()
        jm = max(0, float(cfg.jitter_ms))
        if jm <= 0:
            return 0.0
        h = hashlib.md5(f"{rid}|{cfg.diag_seed}|jit".encode()).hexdigest()
        seed = int(h[:16], 16)
        return random.Random(seed).uniform(0.0, jm)

    def _record_inflight(self, phase: str, rid: str, n_tok: int, n_req: int) -> None:
        if len(self._inflight_series) >= _DIAG_CAP:
            return
        self._inflight_series.append(
            {
                "ts_ms": int(time.time() * 1000),
                "phase": phase,
                "request_id": rid,
                "inflight_tokens": n_tok,
                "inflight_requests": n_req,
            }
        )

    def get_diagnostics_export(self) -> Dict[str, Any]:
        scatter = [
            {
                "request_id": s["request_id"],
                "size_bucket": s["size_bucket"],
                "inflight_tokens": s["inflight_tokens"],
                "latency_ms": s["final_latency_ms"],
            }
            for s in self._ts_samples
        ]
        return {
            "completion_samples": list(self._ts_samples),
            "inflight_tokens_over_time": list(self._inflight_series),
            "congestion_factor_over_time": list(self._cf_series),
            "latency_vs_inflight_tokens_scatter": scatter,
        }

    def _congestion_factor(self, n_req: int, n_tok: int) -> float:
        cfg = self._cfg()
        token_term = 0.0
        thr_tok = int(cfg.threshold_tokens)
        if thr_tok > 0 and cfg.congestion_alpha > 0:
            excess = max(0, n_tok - thr_tok)
            token_term = cfg.congestion_alpha * excess / float(thr_tok)
        req_term = 0.0
        thr_r = int(cfg.threshold_requests)
        if thr_r > 0 and cfg.congestion_alpha_requests > 0:
            req_term = cfg.congestion_alpha_requests * max(0, n_req - thr_r)
        return 1.0 + token_term + req_term

    async def complete(self, sched: ScheduledRequest) -> dict:
        cfg = self._cfg()
        load = self.congestion_load_units(sched)
        await self._congestion.enter(load)
        try:
            n_req, n_tok = await self._congestion.snapshot()
            self._record_inflight("after_enter", sched.request_id, n_tok, n_req)

            factor = self._congestion_factor(n_req, n_tok)
            self._last_congestion_factor = float(factor)
            p50 = self._effective_work_p50(sched)
            base_ms = float(cfg.base_per_token_ms) * p50
            jitter = self._jitter(sched.request_id)
            latency_ms = base_ms * factor + jitter
            latency_ms = max(1.0, latency_ms)

            ts = int(time.time() * 1000)
            if len(self._cf_series) < _DIAG_CAP:
                self._cf_series.append(
                    {
                        "ts_ms": ts,
                        "request_id": sched.request_id,
                        "congestion_factor": round(factor, 6),
                        "inflight_tokens": n_tok,
                    }
                )

            await asyncio.sleep(latency_ms / 1000.0)

            lo_o = max(1, p50 - 2)
            out_tok = det_int(sched.request_id + "|o", lo_o, p50 + 10)

            sample = {
                "ts_ms": ts,
                "request_id": sched.request_id,
                "size_bucket": sched.profile.size_bucket,
                "inflight_requests": n_req,
                "inflight_tokens": n_tok,
                "congestion_factor": round(factor, 6),
                "base_latency_ms": round(base_ms, 4),
                "jitter_ms": round(jitter, 4),
                "final_latency_ms": round(latency_ms, 4),
                "load_tokens": load,
            }
            if len(self._ts_samples) < _DIAG_CAP:
                self._ts_samples.append(sample)

            logger.debug(
                "mock id=%s lat=%.1f factor=%.4f inflight_tok=%s",
                sched.request_id,
                latency_ms,
                factor,
                n_tok,
            )
            return {
                "latency_ms": latency_ms,
                "output_tokens": out_tok,
                "mock": True,
                "congestion_factor": factor,
            }
        finally:
            await self._congestion.exit(load)
            n_req2, n_tok2 = await self._congestion.snapshot()
            self._record_inflight("after_exit", sched.request_id, n_tok2, n_req2)
