"""应用配置：支持环境变量与 .env 覆盖。"""

from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 路径（若单独设置 DB_PATH / FAISS_INDEX_PATH 则优先；否则落在 data_dir 下）
    project_root: Path = Path(__file__).resolve().parent
    data_dir: Path = Path(__file__).resolve().parent / "data"
    db_path: Path | None = None
    faiss_index_path: Path | None = None

    # 模型
    # SageSched 优化：多语言 embedder（支持中英文跨语言检索）
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    # 检索
    # SageSched 生产实践：top_k 取 5，避免在小池子上 collapse 到全局均值
    top_k_neighbors: int = 5
    min_neighbors_for_retrieval: int = 3
    # 分布直方图 bin 数（debug / 报告）
    distribution_histogram_bins: int = 8
    # 每次 ingest 后是否写盘 FAISS（小规模 MVP 默认开启）
    faiss_autosave: bool = True
    # 模拟器 v2：置信度低于该阈值时更保守（抬高 inflight 成本估计）
    simulator_v2_low_confidence: float = 0.35

    # SageSched 优化：相似度阈值（论文默认 0.8）
    similarity_threshold: float = 0.8
    # 是否启用严格相似度过滤
    enable_strict_similarity_filtering: bool = True
    # 宽松阈值（严格过滤不足时使用）
    relaxed_similarity_threshold: float = 0.6

    # SageSched 优化：历史窗口大小（论文默认 10000）
    history_window_size: int = 10000

    # Gittins Index 配置
    gittins_num_buckets: int = 10
    gittins_low_confidence_threshold: float = 0.35
    gittins_heuristic_penalty: float = 1.5

    # 服务
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _resolve_paths(self):
        data = self.data_dir
        if self.db_path is None:
            object.__setattr__(self, "db_path", data / "history.db")
        if self.faiss_index_path is None:
            object.__setattr__(self, "faiss_index_path", data / "faiss.index")
        return self


settings = Settings()
