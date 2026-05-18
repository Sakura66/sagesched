"""
Dual-pool (tenant / global) neighbor selection on top of a single FAISS index.

Tenant scope: explicit tenant_id when present; otherwise pseudo-scope
(provider, model, task_type).

在满足 min_neighbors 的前提下，与旧版一致：使用「首个达标层级」中的**全部**近邻
（在 top_k 检索结果内），而不是截断为 min_neighbors 条。

SageSched 优化：
- 添加相似度阈值过滤（论文默认 0.8）
- 只保留高相似度邻居以提高预测质量
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

from app.services.confidence import FallbackLevel


@dataclass(frozen=True)
class RetrievalConfig:
    """检索配置，基于 SageSched 论文最佳实践（v3：生产模式）。"""

    # 相似度阈值（SageSched 默认 0.8，生产降到 0.55 适配多语言 embedder 实际分布）
    similarity_threshold: float = 0.55

    # 严格相似度过滤始终启用
    enable_strict_filtering: bool = True

    # 宽松阈值（仅在 strict 不够时启用一档 relaxed；再不够直接 abstain）
    relaxed_similarity_threshold: float = 0.40

    # 软回退：strict→relaxed→abstain（不再退到无门槛原始邻居）
    enable_soft_fallback: bool = True


DEFAULT_RETRIEVAL_CONFIG = RetrievalConfig()


def filter_by_similarity_threshold(
    paired: List[Tuple[dict, float]],
    *,
    threshold: float,
    min_neighbors: int,
    config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
) -> Tuple[List[Tuple[dict, float]], bool]:
    """
    根据相似度阈值过滤邻居。

    Args:
        paired: (row, similarity) 列表
        threshold: 相似度阈值
        min_neighbors: 最小邻居数
        config: 检索配置

    Returns:
        (filtered_paired, used_relaxed): 过滤后的列表和是否使用了宽松阈值
    """
    if not config.enable_strict_filtering:
        return paired, False

    # 严格过滤
    strict_filtered = [(r, s) for r, s in paired if s >= threshold]

    if len(strict_filtered) >= min_neighbors:
        return strict_filtered, False

    # 软回退：使用宽松阈值
    if config.enable_soft_fallback:
        relaxed_filtered = [(r, s) for r, s in paired
                          if s >= config.relaxed_similarity_threshold]
        if len(relaxed_filtered) >= min_neighbors:
            return relaxed_filtered, True

    # 生产模式：严格 + relaxed 都不够 → 返回空列表，触发上层 abstain 路径
    # （不再无脑兜底原始邻居，因为那些都是低质量假信号）
    return [], True


def pseudo_scope_key(
    *,
    tenant_id: str | None,
    provider: str,
    model: str,
    task_type: str,
) -> str:
    tid = (tenant_id or "").strip()
    if tid:
        return f"tenant:{tid}"
    p, m, t = provider.strip().lower(), model.strip().lower(), task_type.strip().lower()
    return f"pseudo:{p}|{m}|{t}"


def row_scope_key(row: dict[str, Any]) -> str:
    tid = row.get("tenant_id")
    if tid is not None and str(tid).strip():
        return f"tenant:{str(tid).strip()}"
    return pseudo_scope_key(
        tenant_id=None,
        provider=str(row.get("provider", "")),
        model=str(row.get("model", "")),
        task_type=str(row.get("task_type", "")),
    )


def _ok_success(r: dict[str, Any]) -> bool:
    return bool(r.get("success", True))


def _rows_to_sims(rows: list[dict[str, Any]], sim_map: dict[int, float]) -> list[float]:
    return [float(sim_map.get(int(r["id"]), 0.0)) for r in rows]


def _waterfall_use_rows(
    paired: list[tuple[dict[str, Any], float]],
    *,
    req_model: str,
    min_neighbors: int,
) -> tuple[list[dict[str, Any]], list[float]]:
    """
    与旧 predictor 一致：在 ordered 上分层，首个 len>=min_neighbors 的层返回该层**全部**行。
    """
    if not paired:
        return [], []
    ordered = [r for r, _ in paired]
    sim_map = {int(r["id"]): float(s) for r, s in paired}

    successful = [r for r in ordered if _ok_success(r)]
    same_model_ok = [r for r in successful if str(r.get("model", "")) == req_model]
    same_model_any = [r for r in ordered if str(r.get("model", "")) == req_model]

    for pool in (same_model_ok, successful, same_model_any, ordered):
        if len(pool) >= min_neighbors:
            return pool, _rows_to_sims(pool, sim_map)
    return [], []


def _best_partial_pool(
    paired: list[tuple[dict[str, Any], float]],
    req_model: str,
) -> list[dict[str, Any]]:
    """无层满足 min 时，取优先级最高的非空层（用于与 global 拼接）。"""
    if not paired:
        return []
    ordered = [r for r, _ in paired]
    successful = [r for r in ordered if _ok_success(r)]
    same_model_ok = [r for r in successful if str(r.get("model", "")) == req_model]
    same_model_any = [r for r in ordered if str(r.get("model", "")) == req_model]
    for pool in (same_model_ok, successful, same_model_any, ordered):
        if pool:
            return list(pool)
    return []


def select_dual_pool_neighbors(
    paired_all: list[tuple[dict[str, Any], float]],
    *,
    scope_key: str,
    req_model: str,
    min_neighbors: int,
    retrieval_config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
) -> tuple[list[dict[str, Any]], list[float], FallbackLevel, dict[str, Any]]:
    """
    paired_all: FAISS order (row, similarity).

    Returns:
        (rows, similarities, fallback_level, retrieval_metadata)
        retrieval_metadata 包含过滤统计信息
    """
    # 首先应用相似度阈值过滤
    filtered_paired, used_relaxed = filter_by_similarity_threshold(
        paired_all,
        threshold=retrieval_config.similarity_threshold,
        min_neighbors=min_neighbors,
        config=retrieval_config,
    )

    retrieval_metadata = {
        "original_count": len(paired_all),
        "filtered_count": len(filtered_paired),
        "similarity_threshold": retrieval_config.similarity_threshold,
        "used_relaxed_threshold": used_relaxed,
        "filter_ratio": len(filtered_paired) / max(1, len(paired_all)),
    }

    tenant_paired = [(r, s) for r, s in filtered_paired if row_scope_key(r) == scope_key]
    tenant_id_set = {int(r["id"]) for r, _ in tenant_paired}

    t_rows, t_sims = _waterfall_use_rows(
        tenant_paired, req_model=req_model, min_neighbors=min_neighbors
    )
    if len(t_rows) >= min_neighbors:
        retrieval_metadata["tenant_neighbor_count"] = len(t_rows)
        return t_rows, t_sims, "tenant_neighbors", retrieval_metadata

    global_paired = [(r, s) for r, s in filtered_paired if int(r["id"]) not in tenant_id_set]
    sim_map = {int(r["id"]): float(s) for r, s in paired_all}

    # 租户优先：部分租户近邻 + 全局（FAISS 序）补齐，再判定 mixed / global
    partial_t = _best_partial_pool(tenant_paired, req_model)
    seen: set[int] = set()
    merged: list[dict[str, Any]] = []
    for r in partial_t:
        rid = int(r["id"])
        if rid not in seen:
            seen.add(rid)
            merged.append(r)
    for r, _s in global_paired:
        rid = int(r["id"])
        if rid in seen:
            continue
        seen.add(rid)
        merged.append(r)
        if len(merged) >= min_neighbors:
            break

    if len(merged) >= min_neighbors:
        use_rows = merged
        use_sims = _rows_to_sims(use_rows, sim_map)
        n_tenant = sum(1 for r in use_rows if int(r["id"]) in tenant_id_set)
        retrieval_metadata["tenant_neighbor_count"] = n_tenant
        retrieval_metadata["global_neighbor_count"] = len(use_rows) - n_tenant
        if n_tenant == 0:
            return use_rows, use_sims, "global_neighbors", retrieval_metadata
        if n_tenant == len(use_rows):
            return use_rows, use_sims, "tenant_neighbors", retrieval_metadata
        return use_rows, use_sims, "mixed_neighbors", retrieval_metadata

    # 无可用租户信号时，退回纯全局瀑布
    g_rows, g_sims = _waterfall_use_rows(
        global_paired, req_model=req_model, min_neighbors=min_neighbors
    )
    if len(g_rows) >= min_neighbors:
        retrieval_metadata["global_neighbor_count"] = len(g_rows)
        return g_rows, g_sims, "global_neighbors", retrieval_metadata

    retrieval_metadata["fallback_reason"] = "insufficient_neighbors"
    return [], [], "heuristic_prior", retrieval_metadata
