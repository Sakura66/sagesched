"""
FAISS 向量索引：归一化向量 + 内积 = 余弦相似度。

SageSched 优化：
- 支持 FIFO 滑动窗口，限制历史大小（论文默认 10000）
- 自动清理过期向量
- 线程安全：所有 index 操作通过 RLock 保护
"""

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional, Set

import faiss
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SlidingWindowConfig:
    """滑动窗口配置。"""

    # 最大历史记录数（论文默认 10000）
    max_history_size: int = 10000

    # 是否启用滑动窗口
    enabled: bool = True

    # 触发清理的阈值比例（超过 max_history_size * threshold 时触发）
    cleanup_threshold: float = 1.1

    # 批量清理时保留的比例
    cleanup_retain_ratio: float = 0.9


DEFAULT_SLIDING_WINDOW_CONFIG = SlidingWindowConfig()


class FaissVectorStore:
    def __init__(
        self,
        dim: int,
        index_path: Path,
        *,
        sliding_window_config: SlidingWindowConfig | None = None,
    ) -> None:
        self.dim = dim
        self.index_path = index_path
        base = faiss.IndexFlatIP(dim)
        self.index = faiss.IndexIDMap(base)
        self._loaded = False
        self._lock = threading.RLock()

        # 滑动窗口支持
        self.window_config = sliding_window_config or DEFAULT_SLIDING_WINDOW_CONFIG
        # 使用 deque 维护插入顺序（FIFO）
        self._id_queue: Deque[int] = deque()
        self._id_set: Set[int] = set()

    def load_or_empty(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self.index_path.exists():
                try:
                    loaded = faiss.read_index(str(self.index_path))
                    if loaded.d != self.dim:
                        logger.warning(
                            "FAISS dim mismatch (file=%s vs config=%s), starting empty",
                            loaded.d,
                            self.dim,
                        )
                        return
                    self.index = loaded
                    self._loaded = True
                    logger.info(
                        "Loaded FAISS index from %s (ntotal=%s)",
                        self.index_path,
                        self.index.ntotal,
                    )
                except Exception as e:
                    logger.warning("Failed to load FAISS index: %s", e)
            else:
                logger.info("No FAISS index file, using empty index")

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            faiss.write_index(self.index, str(self.index_path))
        logger.info("Saved FAISS index to %s (ntotal=%s)", self.index_path, self.index.ntotal)

    def add(self, row_id: int, vector: np.ndarray) -> None:
        """vector shape (1, dim) 或 (dim,)，已 L2 归一化。"""
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if v.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {v.shape[1]}")
        faiss.normalize_L2(v)
        ids = np.array([row_id], dtype=np.int64)
        with self._lock:
            self.index.add_with_ids(v, ids)

            # 维护滑动窗口
            if self.window_config.enabled:
                if row_id not in self._id_set:
                    self._id_queue.append(row_id)
                    self._id_set.add(row_id)
                self._maybe_cleanup()

    def add_batch(self, row_ids: list[int], vectors: np.ndarray) -> None:
        """vectors (n, dim)。"""
        if not row_ids:
            return
        m = np.asarray(vectors, dtype=np.float32)
        if m.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {m.shape[1]}")
        faiss.normalize_L2(m)
        ids = np.array(row_ids, dtype=np.int64)
        with self._lock:
            self.index.add_with_ids(m, ids)

            # 维护滑动窗口
            if self.window_config.enabled:
                for rid in row_ids:
                    if rid not in self._id_set:
                        self._id_queue.append(rid)
                        self._id_set.add(rid)
                self._maybe_cleanup()

    def search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        """返回 (ids, similarities)，similarity 为内积（归一化后即余弦相似度）。"""
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        with self._lock:
            k = min(k, max(1, self.index.ntotal))
            if self.index.ntotal == 0:
                return [], []
            sims, ids = self.index.search(q, k)
        out_ids: list[int] = []
        out_sims: list[float] = []
        for i in range(ids.shape[1]):
            idx = int(ids[0, i])
            if idx < 0:
                continue
            out_ids.append(idx)
            out_sims.append(float(sims[0, i]))
        return out_ids, out_sims

    def clear(self) -> None:
        with self._lock:
            base = faiss.IndexFlatIP(self.dim)
            self.index = faiss.IndexIDMap(base)
            self._id_queue.clear()
            self._id_set.clear()
        logger.info("FAISS index cleared")

    def _maybe_cleanup(self) -> None:
        """根据滑动窗口配置，清理过期向量。"""
        if not self.window_config.enabled:
            return

        max_size = self.window_config.max_history_size
        threshold = int(max_size * self.window_config.cleanup_threshold)

        if len(self._id_queue) <= threshold:
            return

        # 计算需要删除的数量
        retain_count = int(max_size * self.window_config.cleanup_retain_ratio)
        remove_count = len(self._id_queue) - retain_count

        if remove_count <= 0:
            return

        # 获取要删除的 IDs（最旧的）
        ids_to_remove: List[int] = []
        for _ in range(remove_count):
            if self._id_queue:
                old_id = self._id_queue.popleft()
                self._id_set.discard(old_id)
                ids_to_remove.append(old_id)

        if ids_to_remove:
            self.remove_ids(ids_to_remove)
            logger.info(
                "Sliding window cleanup: removed %d vectors, remaining %d",
                len(ids_to_remove),
                self.ntotal,
            )

    def remove_ids(self, ids: List[int]) -> int:
        """从索引中删除指定 IDs。返回实际删除的数量。调用方需已持有 _lock。"""
        if not ids:
            return 0

        ids_array = np.array(ids, dtype=np.int64)
        selector = faiss.IDSelectorArray(len(ids_array), faiss.swig_ptr(ids_array))
        removed = self.index.remove_ids(selector)
        return int(removed)

    def get_window_stats(self) -> dict:
        """获取滑动窗口统计信息。"""
        return {
            "enabled": self.window_config.enabled,
            "max_size": self.window_config.max_history_size,
            "current_tracked": len(self._id_queue),
            "index_total": self.ntotal,
            "cleanup_threshold": self.window_config.cleanup_threshold,
        }

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)


_store_singleton: Optional[FaissVectorStore] = None


def get_faiss_store(dim: int, index_path: Path) -> FaissVectorStore:
    global _store_singleton
    if _store_singleton is None or _store_singleton.dim != dim:
        _store_singleton = FaissVectorStore(dim, index_path)
    return _store_singleton
