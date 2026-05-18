"""
Hybrid predictor: ML model (quantile GBM) + semantic retrieval + dual-pool.

v5: ML model 作为 baseline，语义邻居作为修正。
    - ML model: max_tokens, task_type, prompt_tokens → output_tokens (P50/P90)
    - 邻居修正: max_tokens-aware 加权平均，高相似度时 blend 更多邻居信号
    - 保留 fail-open + 分层 abstain
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import Any, Protocol, TYPE_CHECKING

import numpy as np

from app.models.schemas import PredictRequest
from app.storage.database import prompt_hash
from app.services.confidence import compute_confidence_score
from app.services.cost_model import costs_from_output_samples, workload_cost
from app.services.distribution import cost_distribution_summary, output_tokens_distribution_summary
from app.services.embedding_service import EmbeddingService
from app.services.faiss_store import FaissVectorStore
from app.services.normalization import config_signature, normalize_prompt
from app.services.output_model import OutputTokenModel
from app.services.retrieval_strategy import (
    DEFAULT_RETRIEVAL_CONFIG,
    RetrievalConfig,
    pseudo_scope_key,
    select_dual_pool_neighbors,
)
from app.services.token_counter import count_prompt_tokens

if TYPE_CHECKING:
    from app.services.model_profile import ModelProfile, ModelRegistry

logger = logging.getLogger(__name__)

# 默认 bucket 边界（仅在没有 ModelProfile 时使用，兼容旧代码路径）
_BUCKET_SHORT_MAX = 500
_BUCKET_MEDIUM_MAX = 1500
_BUCKET_LONG_MAX = 2500


class HistoryRowsSource(Protocol):
    """Minimal DB surface for predictor (SQLite or strict-replay buffer)."""

    def get_rows_by_ids(self, ids: list[int]) -> list[dict[str, Any]]: ...


def bucket_from_tokens(p50: int) -> str:
    if p50 <= _BUCKET_SHORT_MAX:
        return "short"
    if p50 <= _BUCKET_MEDIUM_MAX:
        return "medium"
    if p50 <= _BUCKET_LONG_MAX:
        return "long"
    return "xlong"


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def _weighted_percentile(
    values: list[float], weights: list[float], q: float
) -> float:
    """
    相似度加权的分位数估计（生产实践）：
    - 把每个邻居按 weight = max(sim, 0)^2 加权
    - 对加权 ECDF 取 q 分位
    - 比简单 percentile 更能体现"高相似度邻居更可信"
    """
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    sorted_vals = np.array([p[0] for p in pairs], dtype=np.float64)
    raw_w = np.array([max(p[1], 0.0) ** 2 for p in pairs], dtype=np.float64)
    if raw_w.sum() <= 1e-9:
        # 退化为均权
        raw_w = np.ones_like(raw_w)
    cum_w = np.cumsum(raw_w)
    cum_w /= cum_w[-1]
    target = q / 100.0
    idx = int(np.searchsorted(cum_w, target, side="left"))
    idx = min(idx, len(sorted_vals) - 1)
    return float(sorted_vals[idx])


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _neighbor_weighted_avg(
    sorted_pairs: list[tuple[dict | tuple, float]],
    query_max_tokens: int,
    quantile: str = "p50",
) -> float:
    """
    max_tokens-aware 加权平均邻居的 output_tokens。

    权重 = similarity² × max_tokens_proximity
    max_tokens_proximity = min(q, n) / max(q, n)  — 惩罚 max_tokens 差异大的邻居

    quantile="p50" 返回加权中位数，quantile="p90" 返回加权 P90。
    """
    if not sorted_pairs:
        return 0.0

    vals = []
    weights = []
    for item in sorted_pairs:
        if isinstance(item, tuple) and len(item) == 2:
            row, sim = item
        else:
            continue
        out = float(row["output_tokens"])
        neighbor_max_tok = int(row.get("max_tokens", 512))
        # max_tokens proximity: 0..1, 越接近越高
        ratio = min(query_max_tokens, neighbor_max_tok) / max(query_max_tokens, neighbor_max_tok, 1)
        w = max(sim, 0.0) ** 2 * (0.3 + 0.7 * ratio)  # 30% base + 70% proximity-adjusted
        vals.append(out)
        weights.append(w)

    if not vals:
        return 0.0

    q = 50.0 if quantile == "p50" else 90.0
    return _weighted_percentile(vals, weights, q)


@dataclass
class RuleFallbackResult:
    p50: int
    p90: int
    risk_score: float


def rule_fallback(
    prompt_tokens: int,
    max_tokens: int,
    temperature: float,
    task_type: str,
) -> RuleFallbackResult:
    """无邻居或邻居过少时的启发式。"""
    task_mult = 1.0
    if task_type in ("code", "coding", "sql"):
        task_mult = 1.35
    elif task_type in ("summarize", "summary", "classify"):
        task_mult = 0.55
    elif task_type in ("creative", "story", "writing"):
        task_mult = 1.2

    temp_factor = 0.85 + 0.25 * min(temperature, 2.0)
    base = min(
        max_tokens,
        max(16, int(prompt_tokens * 0.45 * task_mult * temp_factor)),
    )
    p50 = max(1, min(base, max_tokens))
    p90 = max(p50, min(max_tokens, int(p50 * 1.8 + 32)))

    pt = min(1.0, prompt_tokens / 8000.0)
    mt = min(1.0, max_tokens / 8192.0)
    tf = min(1.0, temperature / 1.5)
    risk = 0.22 + 0.28 * pt + 0.25 * mt + 0.15 * tf
    risk = float(min(0.92, max(0.08, risk)))

    return RuleFallbackResult(p50=p50, p90=p90, risk_score=risk)


def compute_scheduling_risk(
    *,
    p50_out: int,
    p90_out: int,
    p95_cost: float,
    max_cost_ref: float,
    confidence_score: float,
    fallback_level: str,
) -> float:
    """
    调度导向风险 [0,1]：输出尾部、成本尾部、置信度惩罚、启发式保守项。
    """
    tail_ratio = float(p90_out) / max(1.0, float(p50_out))
    tail_term = min(1.0, min(3.0, tail_ratio) / 3.0)
    cost_tail = min(1.0, float(p95_cost) / max(1e-9, float(max_cost_ref)))
    conf_penalty = (1.0 - float(confidence_score)) * 0.35
    heuristic_bump = 0.18 if fallback_level == "heuristic_prior" else 0.0
    raw = 0.28 * tail_term + 0.32 * cost_tail + conf_penalty + heuristic_bump
    return float(min(0.99, max(0.02, raw)))


def fail_open_prediction(
    req: PredictRequest,
    *,
    reason: str,
    prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """最保守可解释默认值（embedding/FAISS/DB 全失败时使用）。"""
    pt, _ = (
        count_prompt_tokens(req.prompt, req.model)
        if prompt_tokens is None
        else (prompt_tokens, "")
    )
    fb = rule_fallback(pt, req.max_tokens, req.temperature, req.task_type)
    max_c = workload_cost(pt, req.max_tokens)
    cost_sum = cost_distribution_summary(
        costs_from_output_samples(pt, [float(fb.p50), float(fb.p90)])
    )
    logger.error("predictor fail-open: %s; using heuristic_prior", reason)
    return {
        "size_bucket": bucket_from_tokens(fb.p50),
        "expected_output_tokens_p50": fb.p50,
        "expected_output_tokens_p90": fb.p90,
        "risk_score": round(
            compute_scheduling_risk(
                p50_out=fb.p50,
                p90_out=fb.p90,
                p95_cost=float(cost_sum["p95_cost"]),
                max_cost_ref=max_c,
                confidence_score=0.15,
                fallback_level="heuristic_prior",
            ),
            4,
        ),
        "confidence_score": 0.15,
        "fallback_level": "heuristic_prior",
        "predicted_cost_p50": float(cost_sum["p50_cost"]),
        "predicted_cost_p90": float(cost_sum["p90_cost"]),
        "predicted_cost_p95": float(cost_sum["p95_cost"]),
        "debug_info": {
            "mode": "fail_open",
            "fail_open_reason": reason,
            "prompt_tokens": pt,
            "neighbor_count": 0,
            "similarity_mean": None,
        },
    }


class WorkloadPredictor:
    def __init__(
        self,
        db: HistoryRowsSource,
        faiss_store: FaissVectorStore,
        embedder: EmbeddingService,
        top_k: int,
        min_neighbors: int,
        *,
        histogram_bins: int = 8,
        retrieval_config: RetrievalConfig | None = None,
        model_registry: ModelRegistry | None = None,
        output_model: OutputTokenModel | None = None,
    ) -> None:
        self.db = db
        self.faiss = faiss_store  # fallback FAISS（无 registry 时使用）
        self.embedder = embedder
        self.top_k = top_k
        self.min_neighbors = min_neighbors
        self.histogram_bins = histogram_bins
        self.retrieval_config = retrieval_config or DEFAULT_RETRIEVAL_CONFIG
        self.registry = model_registry
        self.output_model = output_model

    def predict(
        self,
        req: PredictRequest,
        *,
        include_distribution_summary: bool = False,
    ) -> dict[str, Any]:
        try:
            return self._predict_core(req, include_distribution_summary=include_distribution_summary)
        except Exception as e:
            logger.exception("predictor internal error, fail-open: %s", e)
            try:
                return fail_open_prediction(req, reason=str(e))
            except Exception as e2:
                logger.exception("fail-open heuristic failed: %s", e2)
                return {
                    "size_bucket": "medium",
                    "expected_output_tokens_p50": 64,
                    "expected_output_tokens_p90": 128,
                    "risk_score": 0.75,
                    "confidence_score": 0.05,
                    "fallback_level": "heuristic_prior",
                    "predicted_cost_p50": 0.0,
                    "predicted_cost_p90": 0.0,
                    "predicted_cost_p95": 0.0,
                    "debug_info": {
                        "mode": "fail_open_hard",
                        "error": str(e2),
                    },
                }

    def _predict_core(
        self,
        req: PredictRequest,
        *,
        include_distribution_summary: bool,
    ) -> dict[str, Any]:
        # v4: 多 model 路由——从 registry 获取 per-model profile
        profile = None
        active_faiss = self.faiss  # fallback
        active_bucket_fn = bucket_from_tokens  # fallback (global boundaries)

        if self.registry is not None:
            profile = self.registry.get_profile(req.model)
            active_faiss = profile.faiss_store
            active_bucket_fn = profile.boundaries.bucket_from_tokens

        text_for_embed = normalize_prompt(req.prompt)
        prompt_tokens, enc_used = count_prompt_tokens(req.prompt, req.model)
        ph = prompt_hash(req.prompt)

        try:
            vec = self.embedder.embed(text_for_embed)
        except Exception as e:
            logger.warning("embedding failed, heuristic fallback: %s", e)
            fb = rule_fallback(
                prompt_tokens, req.max_tokens, req.temperature, req.task_type
            )
            max_c = workload_cost(prompt_tokens, req.max_tokens)
            cs = cost_distribution_summary(
                costs_from_output_samples(prompt_tokens, [float(fb.p50), float(fb.p90)])
            )
            conf = 0.2
            risk = compute_scheduling_risk(
                p50_out=fb.p50,
                p90_out=fb.p90,
                p95_cost=float(cs["p95_cost"]),
                max_cost_ref=max_c,
                confidence_score=conf,
                fallback_level="heuristic_prior",
            )
            out = {
                "size_bucket": bucket_from_tokens(fb.p50),
                "expected_output_tokens_p50": fb.p50,
                "expected_output_tokens_p90": fb.p90,
                "risk_score": round(risk, 4),
                "confidence_score": round(conf, 4),
                "fallback_level": "heuristic_prior",
                "predicted_cost_p50": float(cs["p50_cost"]),
                "predicted_cost_p90": float(cs["p90_cost"]),
                "predicted_cost_p95": float(cs["p95_cost"]),
                "debug_info": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_encoding": enc_used,
                    "prompt_hash_prefix": ph[:16],
                    "neighbor_count": 0,
                    "similarity_mean": None,
                    "mode": "heuristic_prior",
                    "embedding_error": str(e),
                },
            }
            if include_distribution_summary:
                out["output_tokens_distribution_summary"] = output_tokens_distribution_summary(
                    [], max_tokens_cap=req.max_tokens, histogram_bins=self.histogram_bins
                )
                out["cost_distribution_summary"] = cs
            return out

        neighbor_ids: list[int] = []
        sims: list[float] = []
        try:
            neighbor_ids, sims = active_faiss.search(vec, self.top_k)
        except Exception as e:
            logger.warning("faiss search failed: %s", e)

        rows = self.db.get_rows_by_ids(neighbor_ids)
        id_to_row = {int(r["id"]): r for r in rows}
        paired_all: list[tuple[dict[str, Any], float]] = []
        for rid, sim in zip(neighbor_ids, sims):
            r = id_to_row.get(int(rid))
            if r is None:
                continue
            paired_all.append((r, float(sim)))

        scope = pseudo_scope_key(
            tenant_id=req.tenant_id,
            provider=req.provider,
            model=req.model,
            task_type=req.task_type,
        )
        use_rows, use_sims, fallback_level, retrieval_metadata = select_dual_pool_neighbors(
            paired_all,
            scope_key=scope,
            req_model=req.model,
            min_neighbors=self.min_neighbors,
            retrieval_config=self.retrieval_config,
        )

        req_cfg = config_signature(
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            stream=req.stream,
            task_type=req.task_type,
            provider=req.provider,
            model=req.model,
        )

        debug: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "prompt_encoding": enc_used,
            "prompt_hash_prefix": ph[:16],
            "neighbor_count": len(use_rows),
            "similarity_mean": None,
            "tenant_scope": scope,
            "fallback_level": fallback_level,
            "retrieval_metadata": retrieval_metadata,
        }

        # ── v5 hybrid prediction: ML model + neighbor correction ──

        # Step 1: ML model baseline (always available if trained)
        ml_p50, ml_p90 = None, None
        if self.output_model is not None:
            ml_p50, ml_p90 = self.output_model.predict(
                max_tokens=req.max_tokens,
                task_type=req.task_type,
                prompt_tokens=prompt_tokens,
                prompt_char_len=len(req.prompt),
                model=req.model,
            )

        if len(use_rows) < self.min_neighbors:
            # No good neighbors — use ML model as primary, with fallback chain
            best_sim = max((s for _, s in paired_all), default=0.0) if paired_all else 0.0

            if ml_p50 is not None:
                # ML model available — use it directly (much better than heuristic)
                global_p50, global_p90 = ml_p50, ml_p90

                # If weak neighbors exist, blend a little
                if best_sim >= 0.40 and paired_all:
                    weak = sorted(paired_all, key=lambda x: -x[1])[:3]
                    weak_p50 = _neighbor_weighted_avg(
                        weak, req.max_tokens, quantile="p50"
                    )
                    # Light blend: 20% neighbor, 80% model
                    global_p50 = int(round(0.8 * ml_p50 + 0.2 * weak_p50))
                    global_p90 = max(global_p50, ml_p90)
                    conf = 0.45
                    debug["mode"] = "ml_model_weak_blend"
                else:
                    conf = 0.40
                    debug["mode"] = "ml_model_only"
                debug["ml_p50"] = ml_p50
                debug["ml_p90"] = ml_p90
                debug["best_similarity"] = round(best_sim, 4)
            elif best_sim >= 0.40 and paired_all:
                # No ML model, but weak neighbors
                weak = sorted(paired_all, key=lambda x: -x[1])[:3]
                global_p50 = int(round(_neighbor_weighted_avg(weak, req.max_tokens, "p50")))
                global_p90 = int(round(_neighbor_weighted_avg(weak, req.max_tokens, "p90")))
                global_p90 = max(global_p50, int(global_p90 * 1.3))
                conf = 0.25
                debug["mode"] = "abstain_weak_neighbors"
                debug["best_similarity"] = round(best_sim, 4)
            elif profile is not None:
                global_p50, global_p90 = profile.get_global_prior()
                conf = 0.10 if profile.phase >= 2 else 0.05
                debug["mode"] = f"abstain_model_prior_phase{profile.phase}"
                debug["best_similarity"] = round(best_sim, 4)
            else:
                global_p50, global_p90 = 1500, 4500
                conf = 0.05
                debug["mode"] = "abstain_global_default"

            max_c = workload_cost(prompt_tokens, req.max_tokens)
            cs = cost_distribution_summary(
                costs_from_output_samples(
                    prompt_tokens, [float(global_p50), float(global_p90)]
                )
            )
            risk = compute_scheduling_risk(
                p50_out=global_p50,
                p90_out=global_p90,
                p95_cost=float(cs["p95_cost"]),
                max_cost_ref=max_c,
                confidence_score=conf,
                fallback_level="heuristic_prior",
            )
            debug["similarity_mean"] = (
                round(float(np.mean(sims)), 4) if sims else None
            )
            out = {
                "size_bucket": active_bucket_fn(global_p50),
                "expected_output_tokens_p50": global_p50,
                "expected_output_tokens_p90": global_p90,
                "risk_score": round(risk, 4),
                "confidence_score": round(conf, 4),
                "fallback_level": "heuristic_prior",
                "predicted_cost_p50": float(cs["p50_cost"]),
                "predicted_cost_p90": float(cs["p90_cost"]),
                "predicted_cost_p95": float(cs["p95_cost"]),
                "debug_info": debug,
            }
            if include_distribution_summary:
                out["output_tokens_distribution_summary"] = output_tokens_distribution_summary(
                    [], max_tokens_cap=req.max_tokens, histogram_bins=self.histogram_bins
                )
                out["cost_distribution_summary"] = cs
            return out

        # ── Step 2: Good neighbors exist — hybrid blend ──
        outs = [float(r["output_tokens"]) for r in use_rows]
        sorted_pairs = sorted(zip(use_rows, use_sims), key=lambda x: -x[1])
        mean_sim = float(np.mean(use_sims)) if use_sims else 0.0

        # Neighbor prediction: max_tokens-aware weighted average
        nb_p50 = _neighbor_weighted_avg(sorted_pairs, req.max_tokens, "p50")
        nb_p90 = _neighbor_weighted_avg(sorted_pairs, req.max_tokens, "p90")

        if ml_p50 is not None:
            # Hybrid blend: sigmoid-gated by similarity
            # High sim → trust neighbors more; low sim → trust model more
            alpha = _sigmoid(8.0 * (mean_sim - 0.55))  # ~0 when sim<0.45, ~1 when sim>0.65
            p50_raw = alpha * nb_p50 + (1.0 - alpha) * ml_p50
            p90_raw = alpha * nb_p90 + (1.0 - alpha) * ml_p90
            debug["blend_alpha"] = round(alpha, 4)
            debug["ml_p50"] = ml_p50
            debug["ml_p90"] = ml_p90
            debug["nb_p50"] = int(round(nb_p50))
            debug["nb_p90"] = int(round(nb_p90))
            debug["mode"] = "hybrid_ml_retrieval"
        else:
            # No ML model — pure neighbor prediction (improved weighting)
            p50_raw = nb_p50
            p90_raw = nb_p90
            debug["mode"] = "retrieval_weighted_avg"

        p50_i = max(1, int(round(p50_raw)))
        # P90 safety: ensure adequate tail coverage
        # Conservative floor = max(neighbor outputs) × 1.25
        actual_max_neighbor = max(outs) if outs else p50_raw
        conservative_p90 = actual_max_neighbor * 1.25
        p90_i = max(p50_i, int(round(max(p90_raw, conservative_p90))))

        tok_summary = output_tokens_distribution_summary(
            outs, max_tokens_cap=req.max_tokens, histogram_bins=self.histogram_bins
        )
        cost_samples = costs_from_output_samples(prompt_tokens, outs)
        cost_sum = cost_distribution_summary(cost_samples)

        timeouts = sum(1 for r in use_rows if r.get("timeout"))
        timeout_rate = timeouts / len(use_rows)
        mean_sim = float(np.mean(use_sims)) if use_sims else 0.0
        debug["similarity_mean"] = round(mean_sim, 4)
        debug["timeout_rate_neighbors"] = round(timeout_rate, 4)
        if "mode" not in debug:
            debug["mode"] = "retrieval_stats"

        conf = compute_confidence_score(
            fallback_level=fallback_level,  # type: ignore[arg-type]
            neighbor_count=len(use_rows),
            similarities=use_sims,
            req_cfg=req_cfg,
            use_rows=use_rows,
            min_neighbors=self.min_neighbors,
        )
        max_c = workload_cost(prompt_tokens, req.max_tokens)
        risk = compute_scheduling_risk(
            p50_out=p50_i,
            p90_out=p90_i,
            p95_cost=float(cost_sum["p95_cost"]),
            max_cost_ref=max_c,
            confidence_score=conf,
            fallback_level=fallback_level,
        )

        # 预测延迟（用于拥塞检测基线）
        predicted_latency_ms = 0.0
        if self.output_model is not None:
            predicted_latency_ms = self.output_model.predict_latency_ms(req.model, p50_i)

        out = {
            "size_bucket": active_bucket_fn(p50_i),
            "expected_output_tokens_p50": p50_i,
            "expected_output_tokens_p90": p90_i,
            "risk_score": round(risk, 4),
            "confidence_score": round(conf, 4),
            "fallback_level": fallback_level,
            "predicted_cost_p50": float(cost_sum["p50_cost"]),
            "predicted_cost_p90": float(cost_sum["p90_cost"]),
            "predicted_cost_p95": float(cost_sum["p95_cost"]),
            "predicted_latency_ms": round(predicted_latency_ms, 0),
            "debug_info": debug,
        }
        # v4: 附加 model profile 信息
        if profile is not None:
            out["debug_info"]["model_profile"] = profile.to_dict()
        if include_distribution_summary:
            out["output_tokens_distribution_summary"] = tok_summary
            out["cost_distribution_summary"] = cost_sum
        return out
