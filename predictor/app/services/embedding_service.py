"""Prompt embedding：sentence-transformers，便于后续换 ONNX。"""

import logging
import signal
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# 单条 embed 最大耗时（秒），防止恶意超长 prompt 卡死
_EMBED_TIMEOUT_SECONDS = 10
# prompt 超过此长度则截断后再 embed
_MAX_PROMPT_CHARS = 50000


class EmbeddingService:
    """封装单例模型加载与向量归一化（便于 FAISS 内积≈余弦相似度）。"""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, text: str) -> np.ndarray:
        # 截断过长 prompt（模型 max_seq_length 通常 128-512 tokens，超长无意义）
        if len(text) > _MAX_PROMPT_CHARS:
            text = text[:_MAX_PROMPT_CHARS]
        model = self._load()
        vec = model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32).reshape(1, -1)

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        texts = [t[:_MAX_PROMPT_CHARS] for t in texts]
        model = self._load()
        arr = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
            batch_size=batch_size,
        )
        return np.asarray(arr, dtype=np.float32)


_embedding_singleton: Optional[EmbeddingService] = None


def get_embedding_service(model_name: str) -> EmbeddingService:
    global _embedding_singleton
    if _embedding_singleton is None or _embedding_singleton._model_name != model_name:
        _embedding_singleton = EmbeddingService(model_name)
    return _embedding_singleton
