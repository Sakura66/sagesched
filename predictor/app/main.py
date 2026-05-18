"""Predictor API 入口。"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

# 保证 `python -m uvicorn app.main:app` 与脚本导入时能找到 predictor 包
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from settings import Settings, settings as default_settings

from app.api.routes import router
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.faiss_store import FaissVectorStore, get_faiss_store
from app.services.model_profile import ModelRegistry
from app.services.output_model import OutputTokenModel
from app.services.predictor import WorkloadPredictor
from app.storage.database import HistoryDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_settings: Settings = default_settings
_db: HistoryDatabase | None = None
_faiss: FaissVectorStore | None = None
_embedder: EmbeddingService | None = None
_predictor: WorkloadPredictor | None = None
_registry: ModelRegistry | None = None
_output_model: OutputTokenModel | None = None


def get_settings_dep() -> Settings:
    return _settings


def get_history_db() -> HistoryDatabase:
    assert _db is not None
    return _db


def get_faiss_store_dep() -> FaissVectorStore:
    assert _faiss is not None
    return _faiss


def get_embedder_dep() -> EmbeddingService:
    assert _embedder is not None
    return _embedder


def get_workload_predictor() -> WorkloadPredictor:
    assert _predictor is not None
    return _predictor


def get_model_registry() -> ModelRegistry:
    assert _registry is not None
    return _registry


def get_output_model() -> OutputTokenModel:
    assert _output_model is not None
    return _output_model


def train_output_model_from_db(db: HistoryDatabase, model: OutputTokenModel) -> None:
    """从 DB 加载全部历史样本，构建 model 统计 + 训练 ML model。"""
    import sqlite3
    try:
        db_path = db._db_path
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT prompt, prompt_tokens, max_tokens, model, task_type, output_tokens "
                "FROM history_requests WHERE success=1 ORDER BY id ASC"
            ).fetchall()
        ]
        conn.close()
        if rows:
            # 先构建 per-model 统计
            for r in rows:
                model.update_model_stats(str(r["model"]), int(r["output_tokens"]))
            model.train(rows)
    except Exception as e:
        logger.warning("Failed to train OutputTokenModel: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _settings, _db, _faiss, _embedder, _predictor, _registry, _output_model

    _settings = default_settings
    _settings.data_dir.mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, _settings.log_level.upper(), logging.INFO)
    logging.getLogger().setLevel(log_level)

    _db = HistoryDatabase(_settings.db_path)
    _faiss = get_faiss_store(_settings.embedding_dim, _settings.faiss_index_path)
    _faiss.load_or_empty()
    _embedder = get_embedding_service(_settings.embedding_model_name)

    # v4: 多 model registry — 自动扫描 DB 中所有 model 并预加载 profiles
    _registry = ModelRegistry(
        data_dir=_settings.data_dir,
        db_path=_settings.db_path,
        embedding_dim=_settings.embedding_dim,
        embedder=_embedder,
    )
    _registry.load_all()

    # v5: ML model — quantile GBM for output token prediction
    _output_model = OutputTokenModel()
    train_output_model_from_db(_db, _output_model)

    _predictor = WorkloadPredictor(
        db=_db,
        faiss_store=_faiss,
        embedder=_embedder,
        top_k=_settings.top_k_neighbors,
        min_neighbors=_settings.min_neighbors_for_retrieval,
        histogram_bins=_settings.distribution_histogram_bins,
        model_registry=_registry,
        output_model=_output_model,
    )

    logger.info(
        "Predictor ready: db=%s faiss_ntotal=%s models=%s ml_model=%s",
        _settings.db_path,
        _faiss.ntotal,
        [p["model_name"] for p in _registry.list_profiles()],
        _output_model.to_dict(),
    )
    yield
    if _db:
        _db.close()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Black-box LLM API Predictor",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok", "faiss_ntotal": _faiss.ntotal if _faiss else 0}
