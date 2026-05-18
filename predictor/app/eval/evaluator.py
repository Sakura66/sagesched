"""
离线评估 predictor：支持「全量索引」模式（存在自引用泄漏）与 strict time-ordered replay。

strict replay：对每条样本仅用其之前写入索引的历史做预测，再写入该样本，消除自引用。
"""

from __future__ import annotations

import csv
import json
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.stats import spearmanr

from app.eval.replay_buffer import IncrementalHistoryBuffer
from app.models.schemas import PredictRequest
from app.services.cost_model import workload_cost
from app.services.embedding_service import EmbeddingService
from app.services.faiss_store import FaissVectorStore
from app.services.normalization import normalize_prompt
from app.services.output_model import OutputTokenModel
from app.services.predictor import WorkloadPredictor, bucket_from_tokens
from app.services.token_counter import count_prompt_tokens
from app.storage.database import HistoryDatabase
from settings import Settings, settings as default_settings

logger = logging.getLogger(__name__)

HEAVY_BUCKETS = frozenset({"long", "xlong"})


def true_bucket_from_output_tokens(output_tokens: int) -> str:
    return bucket_from_tokens(int(output_tokens))


def is_heavy_bucket(bucket: str) -> bool:
    return bucket in HEAVY_BUCKETS


def load_samples_from_csv(path: Path) -> list[dict[str, Any]]:
    """CSV 需含列：prompt, output_tokens；可选 tenant_id, max_tokens, temperature, provider, model, stream, task_type, total_latency_ms, success。"""
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = dict(raw)
            row["output_tokens"] = int(row["output_tokens"])
            row["max_tokens"] = int(row.get("max_tokens") or 512)
            row["temperature"] = float(row.get("temperature") or 0.7)
            row["provider"] = row.get("provider") or "openai"
            row["model"] = row.get("model") or "gpt-4.1-mini"
            row["stream"] = str(row.get("stream", "true")).lower() in ("1", "true", "yes")
            row["task_type"] = row.get("task_type") or "general"
            tid = row.get("tenant_id")
            row["tenant_id"] = str(tid).strip() if tid not in (None, "") else None
            tl = row.get("total_latency_ms")
            row["total_latency_ms"] = int(tl) if tl not in (None, "") else None
            s = row.get("success", "true")
            row["success"] = str(s).lower() in ("1", "true", "yes")
            to = row.get("timeout", "false")
            row["timeout"] = str(to).lower() in ("1", "true", "yes")
            rows.append(row)
    return rows


def load_samples_from_sqlite(db_path: Path, *, success_only: bool = True) -> list[dict[str, Any]]:
    db = HistoryDatabase(db_path)
    try:
        return db.fetch_rows_for_eval_replay(success_only=success_only)
    finally:
        db.close()


def row_to_predict_request(row: dict[str, Any]) -> PredictRequest:
    tid = row.get("tenant_id")
    tenant_id = str(tid).strip() if tid not in (None, "") else None
    return PredictRequest(
        prompt=row["prompt"],
        max_tokens=int(row["max_tokens"]),
        temperature=float(row["temperature"]),
        provider=str(row["provider"]),
        model=str(row["model"]),
        stream=bool(row.get("stream", True)),
        task_type=str(row.get("task_type", "general")),
        tenant_id=tenant_id,
    )


def _ensure_prompt_tokens(row: dict[str, Any]) -> dict[str, Any]:
    if int(row.get("prompt_tokens") or 0) > 0:
        return row
    pt, _ = count_prompt_tokens(str(row["prompt"]), str(row.get("model", "gpt-4.1-mini")))
    out = dict(row)
    out["prompt_tokens"] = pt
    return out


@dataclass
class EvalReport:
    sample_count: int = 0
    bucket_accuracy: float = 0.0
    heavy_precision: float = 0.0
    heavy_recall: float = 0.0
    heavy_f1: float = 0.0
    mae_p50: float = 0.0
    mape_p50: float = 0.0
    p90_coverage: float = 0.0
    spearman_corr: Optional[float] = None
    risk_score_group_stats: list[dict[str, Any]] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)

    # SageSched 新增指标
    ttlt_improvement: Optional[float] = None  # TTLT 改进百分比
    scheduling_efficiency: Optional[float] = None  # 调度效率
    gittins_correlation: Optional[float] = None  # Gittins Index 与实际成本的相关性

    def to_dict(self) -> dict[str, Any]:
        d = {
            "sample_count": self.sample_count,
            "bucket_accuracy": round(self.bucket_accuracy, 6),
            "heavy_precision": round(self.heavy_precision, 6),
            "heavy_recall": round(self.heavy_recall, 6),
            "heavy_f1": round(self.heavy_f1, 6),
            "mae_p50": round(self.mae_p50, 4),
            "mape_p50": round(self.mape_p50, 6),
            "p90_coverage": round(self.p90_coverage, 6),
            "spearman_corr": (
                None
                if self.spearman_corr is None
                else round(float(self.spearman_corr), 6)
            ),
            "risk_score_group_stats": self.risk_score_group_stats,
            # SageSched 新增指标
            "ttlt_improvement": (
                None
                if self.ttlt_improvement is None
                else round(float(self.ttlt_improvement), 4)
            ),
            "scheduling_efficiency": (
                None
                if self.scheduling_efficiency is None
                else round(float(self.scheduling_efficiency), 4)
            ),
            "gittins_correlation": (
                None
                if self.gittins_correlation is None
                else round(float(self.gittins_correlation), 6)
            ),
        }
        d.update(self.extras)
        return d

    def to_markdown(self) -> str:
        d = self.to_dict()
        lines = [
            "# Predictor offline evaluation",
            "",
            f"- **strict_replay**: {d.get('strict_replay', False)}",
            f"- **sample_count**: {d['sample_count']}",
            f"- **bucket_accuracy**: {d['bucket_accuracy']}",
            f"- **heavy_precision**: {d['heavy_precision']}",
            f"- **heavy_recall**: {d['heavy_recall']}",
            f"- **heavy_f1**: {d['heavy_f1']}",
            f"- **mae_p50**: {d['mae_p50']}",
            f"- **mape_p50**: {d['mape_p50']}",
            f"- **p90_coverage**: {d['p90_coverage']}",
            f"- **spearman_corr**: {d['spearman_corr']}",
            "",
            "## risk_score_group_stats",
            "",
        ]
        for g in d["risk_score_group_stats"]:
            r0, r1 = float(g.get("risk_lo", 0)), float(g.get("risk_hi", 0))
            ml = g.get("mean_latency_ms")
            ml_s = f"{ml:.1f}" if isinstance(ml, (int, float)) else str(ml)
            lines.append(
                f"- bin={g.get('bin')} count={g.get('count')} "
                f"risk=[{r0:.3f},{r1:.3f}] mean_latency_ms={ml_s} "
                f"heavy_rate={g.get('heavy_rate')}"
            )
        if d.get("strict_replay_detail"):
            lines += ["", "## Strict replay metadata", "", "```json"]
            lines.append(
                json.dumps(d["strict_replay_detail"], ensure_ascii=False, indent=2)
            )
            lines.append("```")
        return "\n".join(lines)


def _heavy_confusion(y_true: list[bool], y_pred: list[bool]) -> tuple[float, float, float]:
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred):
        if t and p:
            tp += 1
        elif p and not t:
            fp += 1
        elif t and not p:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def _risk_groups(
    risks: np.ndarray,
    latencies: np.ndarray,
    heavy_flags: np.ndarray,
    n_bins: int = 4,
) -> list[dict[str, Any]]:
    if len(risks) == 0:
        return []
    edges = np.quantile(risks, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    stats: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            m = (risks >= lo) & (risks <= hi)
        else:
            m = (risks >= lo) & (risks < hi)
        cnt = int(np.sum(m))
        if cnt == 0:
            stats.append(
                {
                    "bin": i,
                    "risk_lo": float(lo),
                    "risk_hi": float(hi),
                    "count": 0,
                    "mean_latency_ms": None,
                    "heavy_rate": None,
                }
            )
            continue
        stats.append(
            {
                "bin": i,
                "risk_lo": float(lo),
                "risk_hi": float(hi),
                "count": cnt,
                "mean_latency_ms": float(np.mean(latencies[m])),
                "heavy_rate": float(np.mean(heavy_flags[m])),
            }
        )
    return stats


def _pairwise_ordering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Skip ties in y_true."""
    n = len(y_true)
    agree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            total += 1
            if (y_true[i] - y_true[j]) * (y_pred[i] - y_pred[j]) > 0:
                agree += 1
    return agree / total if total else 0.0


def run_evaluation(
    samples: list[dict[str, Any]],
    predictor: WorkloadPredictor,
    *,
    workload_for_corr: str = "p50",
) -> EvalReport:
    """
    对样本逐条调用 predictor（使用当前全量索引）。存在自引用泄漏，仅作对比基线。
    """
    if not samples:
        return EvalReport(sample_count=0, extras={"error": "no samples"})

    yb_true: list[str] = []
    yb_pred: list[str] = []
    heavy_true: list[bool] = []
    heavy_pred: list[bool] = []
    outs = []
    p50s = []
    p90s = []
    risks = []
    lats = []

    for row in samples:
        out_tok = int(row["output_tokens"])
        req = row_to_predict_request(row)
        pred = predictor.predict(req)
        tb = true_bucket_from_output_tokens(out_tok)
        pb = pred["size_bucket"]
        yb_true.append(tb)
        yb_pred.append(pb)
        ht = is_heavy_bucket(tb)
        hp = is_heavy_bucket(pb)
        heavy_true.append(ht)
        heavy_pred.append(hp)
        outs.append(out_tok)
        p50s.append(pred["expected_output_tokens_p50"])
        p90s.append(pred["expected_output_tokens_p90"])
        risks.append(pred["risk_score"])
        lat = row.get("total_latency_ms")
        lats.append(float(lat) if lat is not None else float("nan"))

    outs_a = np.array(outs, dtype=float)
    p50_a = np.array(p50s, dtype=float)
    p90_a = np.array(p90s, dtype=float)
    risks_a = np.array(risks, dtype=float)
    lats_a = np.array(lats, dtype=float)
    heavy_a = np.array([1.0 if h else 0.0 for h in heavy_true], dtype=float)

    bucket_acc = float(np.mean([a == b for a, b in zip(yb_true, yb_pred)]))
    prec, rec, f1 = _heavy_confusion(heavy_true, heavy_pred)
    mae = float(np.mean(np.abs(outs_a - p50_a)))
    mape = _mape(outs_a, p50_a)
    coverage = float(np.mean(p90_a >= outs_a))

    w = p50_a if workload_for_corr == "p50" else p90_a
    if len(w) >= 3 and np.std(w) > 1e-12 and np.std(outs_a) > 1e-12:
        rho, _ = spearmanr(w, outs_a)
        spe = float(rho) if not np.isnan(rho) else None
    else:
        spe = None

    valid_lat = np.isfinite(lats_a)
    group_stats = _risk_groups(
        risks_a[valid_lat], lats_a[valid_lat], heavy_a[valid_lat], n_bins=4
    )

    return EvalReport(
        sample_count=len(samples),
        bucket_accuracy=bucket_acc,
        heavy_precision=prec,
        heavy_recall=rec,
        heavy_f1=f1,
        mae_p50=mae,
        mape_p50=mape,
        p90_coverage=coverage,
        spearman_corr=spe,
        risk_score_group_stats=group_stats,
        extras={
            "workload_for_spearman": workload_for_corr,
            "strict_replay": False,
            "note": "全量索引评估：存在自引用泄漏，建议以 strict_replay 为准。",
        },
    )


def run_strict_replay_evaluation(
    samples: list[dict[str, Any]],
    *,
    cfg: Optional[Settings] = None,
) -> EvalReport:
    """
    严格时间序 replay：每条样本预测时仅可见之前写入的索引。
    支持 SQLite 已排序样本或 CSV 行顺序。
    """
    cfg = cfg or default_settings
    if not samples:
        return EvalReport(sample_count=0, extras={"error": "no samples", "strict_replay": True})

    embedder = EmbeddingService(cfg.embedding_model_name)
    tmp_dir = Path(tempfile.mkdtemp(prefix="predictor_strict_replay_"))
    faiss_path = tmp_dir / "replay.faiss"
    store = FaissVectorStore(cfg.embedding_dim, faiss_path)
    store.load_or_empty()
    buf = IncrementalHistoryBuffer()

    # v5: ML model with incremental retraining during replay
    output_model = OutputTokenModel()
    _replay_train_buffer: list[dict[str, Any]] = []
    _REPLAY_RETRAIN_INTERVAL = 30  # retrain every 30 samples

    predictor = WorkloadPredictor(
        db=buf,
        faiss_store=store,
        embedder=embedder,
        top_k=cfg.top_k_neighbors,
        min_neighbors=cfg.min_neighbors_for_retrieval,
        histogram_bins=cfg.distribution_histogram_bins,
        output_model=output_model,
    )

    yb_true: list[str] = []
    yb_pred: list[str] = []
    heavy_true: list[bool] = []
    heavy_pred: list[bool] = []
    outs: list[int] = []
    p50p: list[float] = []
    p90p: list[float] = []
    risks: list[float] = []
    confs: list[float] = []
    fbs: list[str] = []
    pc50: list[float] = []
    pc90: list[float] = []
    act_cost: list[float] = []
    pred_cost_p50: list[float] = []
    pred_cost_p90: list[float] = []
    n_neigh: list[int] = []
    hist_sizes: list[int] = []
    lats: list[float] = []

    for idx, row in enumerate(samples):
        row = _ensure_prompt_tokens(row)
        out_tok = int(row["output_tokens"])
        pt = int(row["prompt_tokens"])
        ac = workload_cost(pt, out_tok)
        req = row_to_predict_request(row)
        pred = predictor.predict(req, include_distribution_summary=False)

        tb = true_bucket_from_output_tokens(out_tok)
        pb = pred["size_bucket"]
        yb_true.append(tb)
        yb_pred.append(pb)
        heavy_true.append(is_heavy_bucket(tb))
        heavy_pred.append(is_heavy_bucket(pb))
        outs.append(out_tok)
        p50p.append(float(pred["expected_output_tokens_p50"]))
        p90p.append(float(pred["expected_output_tokens_p90"]))
        risks.append(float(pred["risk_score"]))
        confs.append(float(pred.get("confidence_score", 0.0)))
        fbs.append(str(pred.get("fallback_level", "heuristic_prior")))
        pc50.append(float(pred.get("predicted_cost_p50", 0.0)))
        pc90.append(float(pred.get("predicted_cost_p90", 0.0)))
        act_cost.append(ac)
        pred_cost_p50.append(float(pred.get("predicted_cost_p50", 0.0)))
        pred_cost_p90.append(float(pred.get("predicted_cost_p90", 0.0)))
        dbg = pred.get("debug_info") or {}
        n_neigh.append(int(dbg.get("neighbor_count", 0)))
        hist_sizes.append(idx)
        lat = row.get("total_latency_ms")
        lats.append(float(lat) if lat is not None else float("nan"))

        rid = buf.add_from_sample(row)
        vec = embedder.embed(normalize_prompt(str(row["prompt"])))
        store.add(rid, vec)

        # v5: 更新 model 统计 + 追加训练集 + 定期 retrain
        output_model.update_model_stats(
            str(row.get("model", "unknown")), int(row["output_tokens"])
        )
        _replay_train_buffer.append(row)
        if len(_replay_train_buffer) % _REPLAY_RETRAIN_INTERVAL == 0:
            output_model.train(list(_replay_train_buffer))

    outs_a = np.array(outs, dtype=float)
    p50_a = np.array(p50p, dtype=float)
    p90_a = np.array(p90p, dtype=float)
    risks_a = np.array(risks, dtype=float)
    lats_a = np.array(lats, dtype=float)
    heavy_a = np.array([1.0 if h else 0.0 for h in heavy_true], dtype=float)
    act_c = np.array(act_cost, dtype=float)
    pr_c50 = np.array(pred_cost_p50, dtype=float)
    pr_c90 = np.array(pred_cost_p90, dtype=float)

    bucket_acc = float(np.mean([a == b for a, b in zip(yb_true, yb_pred)]))
    prec, rec, f1 = _heavy_confusion(heavy_true, heavy_pred)
    mae_p50 = float(np.mean(np.abs(outs_a - p50_a)))
    mae_p90 = float(np.mean(np.abs(outs_a - p90_a)))
    mape_p50 = _mape(outs_a, p50_a)
    coverage = float(np.mean(p90_a >= outs_a))
    mae_cost_p50 = float(np.mean(np.abs(act_c - pr_c50)))
    mae_cost_p90 = float(np.mean(np.abs(act_c - pr_c90)))

    spe_c50 = spe_c90 = None
    if len(pr_c50) >= 3 and np.std(pr_c50) > 1e-12 and np.std(act_c) > 1e-12:
        r0, _ = spearmanr(pr_c50, act_c)
        spe_c50 = float(r0) if not np.isnan(r0) else None
    if len(pr_c90) >= 3 and np.std(pr_c90) > 1e-12 and np.std(act_c) > 1e-12:
        r1, _ = spearmanr(pr_c90, act_c)
        spe_c90 = float(r1) if not np.isnan(r1) else None

    pwo = _pairwise_ordering_accuracy(act_c, pr_c50)

    valid_neighbors = np.array(n_neigh) >= cfg.min_neighbors_for_retrieval
    coverage_neighbors = float(np.mean(valid_neighbors))

    fb_counts: dict[str, int] = {}
    for fb in fbs:
        fb_counts[fb] = fb_counts.get(fb, 0) + 1

    def _layer_metrics(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"count": 0}
        return {
            "count": int(np.sum(mask)),
            "mae_p50": float(np.mean(np.abs(outs_a[mask] - p50_a[mask]))),
            "mae_cost_p90": float(
                np.mean(np.abs(act_c[mask] - pr_c90[mask]))
            ),
        }

    hs = np.array(hist_sizes, dtype=int)
    m0 = (hs < 10) & (hs > 0)
    m1 = (hs >= 10) & (hs < 50)
    m2 = hs >= 50

    conf_a = np.array(confs, dtype=float)
    low_conf = conf_a < cfg.simulator_v2_low_confidence
    high_conf = conf_a >= 0.55

    by_fb: dict[str, Any] = {}
    for level in (
        "tenant_neighbors",
        "mixed_neighbors",
        "global_neighbors",
        "heuristic_prior",
    ):
        mask = np.array([x == level for x in fbs], dtype=bool)
        by_fb[level] = _layer_metrics(mask)

    valid_lat = np.isfinite(lats_a)
    group_stats = _risk_groups(
        risks_a[valid_lat], lats_a[valid_lat], heavy_a[valid_lat], n_bins=4
    )

    detail = {
        "strict_replay": True,
        "history_window_mode": "all_prior_ordered",
        "history_window_max": None,
        "use_tenant_pool": True,
        "use_global_pool": True,
        "tenant_scope_fallback_to_pseudo": True,
        "min_neighbors": cfg.min_neighbors_for_retrieval,
        "top_k_neighbors": cfg.top_k_neighbors,
        "neighbor_hit_rate": round(coverage_neighbors, 6),
        "neighbor_count_quantiles": {
            "p50": float(np.percentile(n_neigh, 50)),
            "p90": float(np.percentile(n_neigh, 90)),
        },
        "fallback_level_counts": fb_counts,
        "heuristic_prior_rate": round(
            fb_counts.get("heuristic_prior", 0) / max(1, len(samples)), 6
        ),
        "mae_p90_tokens": round(mae_p90, 4),
        "mae_cost_p50": round(mae_cost_p50, 4),
        "mae_cost_p90": round(mae_cost_p90, 4),
        "spearman_predicted_cost_p50_vs_actual": spe_c50,
        "spearman_predicted_cost_p90_vs_actual": spe_c90,
        "pairwise_ordering_accuracy_cost_p50": round(pwo, 6),
        "by_history_prefix_size": {
            "1_to_9_prior": _layer_metrics(m0),
            "10_to_49_prior": _layer_metrics(m1),
            "50_plus_prior": _layer_metrics(m2),
        },
        "by_confidence": {
            "low": _layer_metrics(low_conf),
            "high": _layer_metrics(high_conf),
        },
        "by_fallback_level": by_fb,
        "pool_usage_note": "tenant/global 由每条样本的 fallback_level 刻画；双池在单索引上以逻辑分池实现。",
    }

    extras = {
        "strict_replay": True,
        "strict_replay_detail": detail,
        "mae_p90": mae_p90,
        "mae_cost_p50": mae_cost_p50,
        "mae_cost_p90": mae_cost_p90,
        "spearman_cost_p50": spe_c50,
        "spearman_cost_p90": spe_c90,
        "pairwise_ordering_accuracy": pwo,
    }

    return EvalReport(
        sample_count=len(samples),
        bucket_accuracy=bucket_acc,
        heavy_precision=prec,
        heavy_recall=rec,
        heavy_f1=f1,
        mae_p50=mae_p50,
        mape_p50=mape_p50,
        p90_coverage=coverage,
        spearman_corr=spe_c50,
        risk_score_group_stats=group_stats,
        extras=extras,
    )


def build_predictor_from_settings(cfg: Optional[Settings] = None) -> WorkloadPredictor:
    cfg = cfg or default_settings
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    db = HistoryDatabase(cfg.db_path)
    store = FaissVectorStore(cfg.embedding_dim, cfg.faiss_index_path)
    store.load_or_empty()
    embedder = EmbeddingService(cfg.embedding_model_name)
    return WorkloadPredictor(
        db=db,
        faiss_store=store,
        embedder=embedder,
        top_k=cfg.top_k_neighbors,
        min_neighbors=cfg.min_neighbors_for_retrieval,
        histogram_bins=cfg.distribution_histogram_bins,
    )


def evaluate_from_sources(
    *,
    sqlite_path: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    success_only: bool = True,
    cfg: Optional[Settings] = None,
    strict_replay: bool = False,
) -> EvalReport:
    """sqlite 与 csv 二选一；sqlite 优先。"""
    if sqlite_path:
        samples = load_samples_from_sqlite(sqlite_path, success_only=success_only)
    elif csv_path:
        samples = load_samples_from_csv(csv_path)
        if success_only:
            samples = [r for r in samples if r.get("success", True)]
    else:
        raise ValueError("需要 sqlite_path 或 csv_path")

    if strict_replay:
        return run_strict_replay_evaluation(samples, cfg=cfg)

    pred = build_predictor_from_settings(cfg)
    try:
        return run_evaluation(samples, pred)
    finally:
        pred.db.close()
