"""最小可运行测试：成本公式、归一化、严格 replay 无自引用。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from app.eval.replay_buffer import IncrementalHistoryBuffer
from app.services.cost_model import workload_cost
from app.services.faiss_store import FaissVectorStore
from app.services.normalization import normalize_prompt
from app.services.predictor import WorkloadPredictor
from app.services.retrieval_strategy import pseudo_scope_key, select_dual_pool_neighbors
def test_workload_cost_formula() -> None:
    assert workload_cost(10, 20) == 10 * 20 + (20**2) / 2.0


def test_normalize_prompt_collapses_and_strips_uuid() -> None:
    s = "  hello   world  550e8400-e29b-41d4-a716-446655440000  tail  "
    n = normalize_prompt(s)
    assert "550e8400" not in n
    assert n == "hello world tail"


def test_pseudo_scope_key() -> None:
    assert pseudo_scope_key(tenant_id=None, provider="A", model="M", task_type="t") == "pseudo:a|m|t"
    assert pseudo_scope_key(tenant_id="x", provider="A", model="M", task_type="t") == "tenant:x"


def test_dual_pool_mixed() -> None:
    """不同 scope 的行：租户池不足时从 global 补齐。"""
    rows = [
        ({"id": 1, "success": True, "model": "m", "provider": "p", "task_type": "g", "output_tokens": 10}, 0.9),
        ({"id": 2, "success": True, "model": "m", "provider": "p", "task_type": "g", "output_tokens": 12}, 0.8),
        ({"id": 3, "success": True, "model": "m", "provider": "p", "task_type": "other", "output_tokens": 14}, 0.7),
        ({"id": 4, "success": True, "model": "m", "provider": "p", "task_type": "other", "output_tokens": 16}, 0.6),
        ({"id": 5, "success": True, "model": "m", "provider": "p", "task_type": "other", "output_tokens": 18}, 0.5),
    ]
    use, sims, fb, metadata = select_dual_pool_neighbors(
        rows,
        scope_key="pseudo:p|m|g",
        req_model="m",
        min_neighbors=3,
    )
    assert fb == "mixed_neighbors"
    assert len(use) >= 3
    assert len(sims) == len(use)
    # 验证 metadata 包含必要信息
    assert "original_count" in metadata
    assert "filtered_count" in metadata


class _FixedEmbed:
    dim = 384

    def embed(self, text: str) -> np.ndarray:
        v = np.ones((1, self.dim), dtype=np.float32)
        v /= np.linalg.norm(v)
        return v


def test_strict_replay_first_sample_no_neighbor_leak() -> None:
    """第一条仅启发式；第二条起可检索到前一条（同向量）。"""
    tmp = Path(tempfile.mkdtemp()) / "t.faiss"
    store = FaissVectorStore(384, tmp)
    store.load_or_empty()
    buf = IncrementalHistoryBuffer()
    pred = WorkloadPredictor(
        db=buf,
        faiss_store=store,
        embedder=_FixedEmbed(),
        top_k=10,
        min_neighbors=1,
        histogram_bins=4,
    )
    from app.models.schemas import PredictRequest

    for i in range(3):
        req = PredictRequest(prompt=f"same {i}", model="m", max_tokens=256)
        out = pred.predict(req)
        if i == 0:
            assert out["fallback_level"] == "heuristic_prior"
        else:
            assert out["debug_info"].get("neighbor_count", 0) >= 1
        rid = buf.add_from_sample(
            {
                "prompt": req.prompt,
                "max_tokens": 256,
                "temperature": 0.7,
                "provider": "openai",
                "model": "m",
                "stream": True,
                "task_type": "general",
                "output_tokens": 50 + i,
                "success": True,
                "timeout": False,
                "prompt_tokens": 10,
            }
        )
        store.add(rid, _FixedEmbed().embed("norm"))
