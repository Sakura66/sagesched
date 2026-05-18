"""调度服务配置。"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    predictor_base_url: str = "http://127.0.0.1:8000"
    max_inflight_tokens: int = 10000
    interactive_inflight_tokens: int = 3000
    heavy_inflight_tokens: int = 7000
    host: str = "0.0.0.0"
    port: int = 8010


settings = Settings()
