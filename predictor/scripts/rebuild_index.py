#!/usr/bin/env python3
"""从 SQLite 全量重算 embedding 并重建 FAISS 索引。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("rebuild_index")

from settings import settings
from app.services.embedding_service import EmbeddingService
from app.services.faiss_store import FaissVectorStore
from app.services.normalization import normalize_prompt
from app.storage.database import HistoryDatabase


def main() -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = HistoryDatabase(settings.db_path)
    store = FaissVectorStore(settings.embedding_dim, settings.faiss_index_path)
    store.clear()
    embedder = EmbeddingService(settings.embedding_model_name)

    batch_ids: list[int] = []
    batch_texts: list[str] = []
    batch_size = 64
    n = 0

    for rid, prompt in db.iter_all_for_rebuild():
        batch_ids.append(rid)
        batch_texts.append(normalize_prompt(prompt))
        if len(batch_ids) >= batch_size:
            vecs = embedder.embed_batch(batch_texts, batch_size=batch_size)
            store.add_batch(batch_ids, vecs)
            n += len(batch_ids)
            logger.info("Indexed %s rows...", n)
            batch_ids = []
            batch_texts = []

    if batch_ids:
        vecs = embedder.embed_batch(batch_texts, batch_size=min(batch_size, len(batch_ids)))
        store.add_batch(batch_ids, vecs)
        n += len(batch_ids)

    store.save()
    db.close()
    logger.info("Done. FAISS ntotal=%s (SQLite rows processed=%s)", store.ntotal, n)


if __name__ == "__main__":
    main()
