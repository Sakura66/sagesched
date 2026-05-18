"""Rule-based confidence and fallback labeling for scheduler guardrails."""

from __future__ import annotations

from typing import Literal

import numpy as np

from app.services.normalization import ConfigSignature, config_match_score

FallbackLevel = Literal[
    "tenant_neighbors",
    "mixed_neighbors",
    "global_neighbors",
    "heuristic_prior",
]


def compute_confidence_score(
    *,
    fallback_level: FallbackLevel,
    neighbor_count: int,
    similarities: list[float],
    req_cfg: ConfigSignature,
    use_rows: list[dict],
    min_neighbors: int,
) -> float:
    """
    Interpretable confidence in [0, 1]: neighbor support + similarity + config alignment.
    """
    if fallback_level == "heuristic_prior":
        return 0.25

    if neighbor_count <= 0 or not similarities:
        return 0.2

    top_k = min(5, len(similarities))
    top_sims = similarities[:top_k]
    top_sim = float(np.max(top_sims))
    mean_sim = float(np.mean(similarities[:neighbor_count]))
    var_sim = float(np.var(similarities[:neighbor_count])) if neighbor_count > 1 else 0.0

    # Neighbor depth vs configured minimum
    depth = min(1.0, neighbor_count / float(max(1, min_neighbors)))

    # Similarity strength (cosine IP on L2-normalized vectors)
    sim_term = 0.55 * mean_sim + 0.25 * top_sim + 0.10 * (1.0 - min(1.0, var_sim * 5.0))

    cfg_align = (
        sum(config_match_score(req_cfg, r) for r in use_rows[: min(8, len(use_rows))])
        / float(min(8, max(1, len(use_rows))))
    )

    pool_bonus = 0.0
    if fallback_level == "tenant_neighbors":
        pool_bonus = 0.08
    elif fallback_level == "mixed_neighbors":
        pool_bonus = 0.04
    elif fallback_level == "global_neighbors":
        pool_bonus = 0.0

    raw = 0.22 * depth + 0.62 * sim_term + 0.18 * cfg_align + pool_bonus
    # Slightly downweight if we barely met min_neighbors
    if neighbor_count == min_neighbors:
        raw *= 0.92

    return float(min(0.99, max(0.05, raw)))
