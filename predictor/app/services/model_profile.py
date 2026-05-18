"""
Per-model profile：每个 LLM model 维护独立的 FAISS index + bucket 边界 + 统计信息。

设计参考 SageSched (Gan et al., 2026)：
- 每个 model 的 history pool 独立（不混用）
- Bucket 边界从该 model 的输出分布自动拟合
- Cold start 四阶段：Phase 0 (无数据) → Phase 1 (少量) → Phase 2 (可用) → Phase 3 (成熟)
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.services.embedding_service import EmbeddingService
from app.services.faiss_store import FaissVectorStore
from app.services.normalization import normalize_prompt

logger = logging.getLogger(__name__)


# Cold start 阶段阈值
PHASE_1_MIN = 1      # 有任何样本就进 Phase 1
PHASE_2_MIN = 30     # 30 样本启用 FAISS retrieval
PHASE_3_MIN = 200    # 200 样本全功能模式

# 默认 bucket 边界（在 auto-compute 之前使用）
DEFAULT_BUCKET_BOUNDARIES = (500, 1500, 2500)

# 自动 recompute bucket 边界的间隔
RECOMPUTE_INTERVAL = 50


@dataclass
class ModelStats:
    """Per-model 输出统计。"""
    n_samples: int = 0
    mean_output: float = 0.0
    p25_output: float = 0.0
    p50_output: float = 0.0
    p75_output: float = 0.0
    p90_output: float = 0.0
    min_output: float = 0.0
    max_output: float = 0.0


@dataclass
class BucketBoundaries:
    """4 档 bucket 边界。"""
    short_max: int = 500
    medium_max: int = 1500
    long_max: int = 2500

    @classmethod
    def from_distribution(cls, outputs: list[float]) -> BucketBoundaries:
        """从输出分布自动拟合。使用 p25/p50/p75 作为边界。"""
        if len(outputs) < 20:
            return cls()  # 样本不够，用默认
        arr = np.array(outputs, dtype=np.float64)
        p25 = int(np.percentile(arr, 25))
        p50 = int(np.percentile(arr, 50))
        p75 = int(np.percentile(arr, 75))
        # 确保单调递增且有最小间隔
        p25 = max(p25, 50)
        p50 = max(p50, p25 + 50)
        p75 = max(p75, p50 + 50)
        return cls(short_max=p25, medium_max=p50, long_max=p75)

    def bucket_from_tokens(self, tokens: int) -> str:
        if tokens <= self.short_max:
            return "short"
        if tokens <= self.medium_max:
            return "medium"
        if tokens <= self.long_max:
            return "long"
        return "xlong"


class ModelProfile:
    """
    一个 LLM model 的完整 prediction profile。

    包含该 model 独立的：
    - FAISS index（只含该 model 的历史 prompt embeddings）
    - Bucket boundaries（从该 model 的输出分布自动拟合）
    - Output distribution statistics
    - Cold start phase tracking
    """

    def __init__(
        self,
        model_name: str,
        data_dir: Path,
        embedding_dim: int,
    ) -> None:
        self.model_name = model_name
        self.data_dir = data_dir
        self.embedding_dim = embedding_dim
        self._lock = threading.Lock()

        # Per-model FAISS index 存储路径
        safe_name = model_name.replace("/", "_").replace(":", "_")
        self.faiss_path = data_dir / "models" / safe_name / "faiss.index"

        # FAISS store (lazy init)
        self._faiss: Optional[FaissVectorStore] = None

        # Stats + boundaries
        self.stats = ModelStats()
        self.boundaries = BucketBoundaries()
        self._last_recompute_n = 0

    @property
    def phase(self) -> int:
        """Cold start 阶段。"""
        n = self.stats.n_samples
        if n >= PHASE_3_MIN:
            return 3
        if n >= PHASE_2_MIN:
            return 2
        if n >= PHASE_1_MIN:
            return 1
        return 0

    @property
    def faiss_store(self) -> FaissVectorStore:
        if self._faiss is None:
            self._faiss = FaissVectorStore(self.embedding_dim, self.faiss_path)
            self._faiss.load_or_empty()
        return self._faiss

    def load_from_db(
        self,
        db_path: Path,
        embedder: EmbeddingService,
    ) -> None:
        """从 DB 加载该 model 的全部历史，重建 FAISS index + stats + boundaries。"""
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row

        # 获取该 model 的所有历史
        rows = conn.execute(
            "SELECT id, prompt, output_tokens FROM history_requests WHERE model = ?",
            (self.model_name,),
        ).fetchall()
        conn.close()

        if not rows:
            logger.info("Model '%s': no history, starting at Phase 0", self.model_name)
            return

        # 重建 FAISS
        store = self.faiss_store
        store.clear()

        batch_ids = []
        batch_texts = []
        outputs = []

        for row in rows:
            batch_ids.append(row["id"])
            batch_texts.append(normalize_prompt(row["prompt"]))
            outputs.append(float(row["output_tokens"]))

        if batch_texts:
            vecs = embedder.embed_batch(batch_texts, batch_size=64)
            store.add_batch(batch_ids, vecs)
            store.save()

        # 更新 stats + boundaries
        self._update_stats(outputs)
        self._maybe_recompute_boundaries(outputs, force=True)

        logger.info(
            "Model '%s': loaded %d samples, phase=%d, boundaries=(%d/%d/%d)",
            self.model_name,
            len(rows),
            self.phase,
            self.boundaries.short_max,
            self.boundaries.medium_max,
            self.boundaries.long_max,
        )

    def ingest(
        self,
        row_id: int,
        prompt: str,
        output_tokens: int,
        embedder: EmbeddingService,
        *,
        autosave: bool = True,
    ) -> None:
        """添加一条新的观测到该 model 的 profile。"""
        with self._lock:
            # 更新 FAISS
            vec = embedder.embed(normalize_prompt(prompt))
            self.faiss_store.add(row_id, vec)
            if autosave:
                self.faiss_store.save()

            # 更新 stats (incremental)
            n = self.stats.n_samples + 1
            old_mean = self.stats.mean_output
            self.stats.mean_output = old_mean + (output_tokens - old_mean) / n
            self.stats.n_samples = n
            if output_tokens > self.stats.max_output:
                self.stats.max_output = float(output_tokens)
            if output_tokens < self.stats.min_output or n == 1:
                self.stats.min_output = float(output_tokens)

            # 定期 recompute boundaries
            if n - self._last_recompute_n >= RECOMPUTE_INTERVAL:
                self._recompute_from_db()

    def _recompute_from_db(self) -> None:
        """从 DB 重新计算 stats 和 boundaries。"""
        try:
            # 需要 db_path，通过 data_dir 推断
            db_path = self.data_dir / "history.db"
            conn = sqlite3.connect(str(db_path))
            rows = conn.execute(
                "SELECT output_tokens FROM history_requests WHERE model = ?",
                (self.model_name,),
            ).fetchall()
            conn.close()
            outputs = [float(r[0]) for r in rows]
            if outputs:
                self._update_stats(outputs)
                self._maybe_recompute_boundaries(outputs, force=True)
        except Exception as e:
            logger.warning("Failed to recompute for model '%s': %s", self.model_name, e)

    def _update_stats(self, outputs: list[float]) -> None:
        if not outputs:
            return
        arr = np.array(outputs, dtype=np.float64)
        self.stats = ModelStats(
            n_samples=len(outputs),
            mean_output=float(np.mean(arr)),
            p25_output=float(np.percentile(arr, 25)),
            p50_output=float(np.percentile(arr, 50)),
            p75_output=float(np.percentile(arr, 75)),
            p90_output=float(np.percentile(arr, 90)),
            min_output=float(np.min(arr)),
            max_output=float(np.max(arr)),
        )

    def _maybe_recompute_boundaries(
        self, outputs: list[float], *, force: bool = False
    ) -> None:
        n = len(outputs)
        if not force and n - self._last_recompute_n < RECOMPUTE_INTERVAL:
            return
        self.boundaries = BucketBoundaries.from_distribution(outputs)
        self._last_recompute_n = n

    def get_global_prior(self) -> tuple[int, int]:
        """
        该 model 的全局 prior (p50, p90)，用于 abstain 路径。

        Cold start 阶段不同策略：
        - Phase 0: 超保守默认值
        - Phase 1: 用已有少量样本的 mean + 大膨胀
        - Phase 2-3: 用真实 p50/p90
        """
        if self.phase == 0:
            return 1500, 5000  # 超保守
        if self.phase == 1:
            p50 = int(self.stats.mean_output)
            p90 = int(self.stats.max_output * 1.3)
            return max(p50, 100), max(p90, p50 + 500)
        # Phase 2-3
        p50 = int(self.stats.p50_output)
        p90 = int(self.stats.p90_output * 1.2)
        return max(p50, 100), max(p90, p50 + 200)

    def to_dict(self) -> dict[str, Any]:
        """导出 profile 信息（给 API response / debug）。"""
        return {
            "model_name": self.model_name,
            "phase": self.phase,
            "n_samples": self.stats.n_samples,
            "bucket_boundaries": {
                "short_max": self.boundaries.short_max,
                "medium_max": self.boundaries.medium_max,
                "long_max": self.boundaries.long_max,
            },
            "output_stats": {
                "mean": round(self.stats.mean_output, 1),
                "p50": round(self.stats.p50_output, 1),
                "p90": round(self.stats.p90_output, 1),
                "min": round(self.stats.min_output, 1),
                "max": round(self.stats.max_output, 1),
            },
        }


class ModelRegistry:
    """
    管理所有 model 的 profiles。

    - 启动时从 DB 扫描所有 distinct models 并预加载
    - 运行时按需创建新 model 的 profile (cold start)
    - 提供统一的 get_profile(model_name) 接口
    """

    def __init__(
        self,
        data_dir: Path,
        db_path: Path,
        embedding_dim: int,
        embedder: EmbeddingService,
    ) -> None:
        self.data_dir = data_dir
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self.embedder = embedder
        self._profiles: dict[str, ModelProfile] = {}
        self._lock = threading.Lock()

    def load_all(self) -> None:
        """启动时从 DB 扫描所有 model 并加载 profiles。"""
        try:
            conn = sqlite3.connect(str(self.db_path))
            rows = conn.execute(
                "SELECT DISTINCT model FROM history_requests"
            ).fetchall()
            conn.close()
            models = [r[0] for r in rows if r[0]]
        except Exception as e:
            logger.warning("Failed to scan models from DB: %s", e)
            models = []

        for model_name in models:
            profile = self._create_profile(model_name)
            profile.load_from_db(self.db_path, self.embedder)
            self._profiles[model_name] = profile

        logger.info(
            "ModelRegistry loaded %d profiles: %s",
            len(self._profiles),
            list(self._profiles.keys()),
        )

    def get_profile(self, model_name: str) -> ModelProfile:
        """获取或创建 model profile。线程安全。"""
        if model_name in self._profiles:
            return self._profiles[model_name]

        with self._lock:
            # Double-check
            if model_name in self._profiles:
                return self._profiles[model_name]

            logger.info(
                "New model '%s' detected — creating profile (Phase 0, cold start)",
                model_name,
            )
            profile = self._create_profile(model_name)
            # 尝试从 DB 加载（可能有之前服务未加载到的数据）
            profile.load_from_db(self.db_path, self.embedder)
            self._profiles[model_name] = profile
            return profile

    def _create_profile(self, model_name: str) -> ModelProfile:
        return ModelProfile(
            model_name=model_name,
            data_dir=self.data_dir,
            embedding_dim=self.embedding_dim,
        )

    def ingest(
        self,
        model_name: str,
        row_id: int,
        prompt: str,
        output_tokens: int,
        *,
        autosave: bool = True,
    ) -> None:
        """向指定 model 的 profile 添加观测。"""
        profile = self.get_profile(model_name)
        profile.ingest(row_id, prompt, output_tokens, self.embedder, autosave=autosave)

    def list_profiles(self) -> list[dict[str, Any]]:
        """列出所有已注册的 model profiles。"""
        return [p.to_dict() for p in self._profiles.values()]
