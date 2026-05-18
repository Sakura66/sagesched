"""API 请求/响应 Pydantic 模型。"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=200000)
    max_tokens: int = Field(512, gt=0, le=131072)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    provider: str = "openai"
    model: str = "gpt-4.1-mini"
    stream: bool = True
    task_type: str = "general"
    tenant_id: Optional[str] = None


class PredictResponse(BaseModel):
    size_bucket: str
    expected_output_tokens_p50: int
    expected_output_tokens_p90: int
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence_score: float = Field(ge=0.0, le=1.0)
    fallback_level: str
    predicted_cost_p50: float
    predicted_cost_p90: float
    predicted_cost_p95: float
    debug_info: dict[str, Any]
    output_tokens_distribution_summary: Optional[dict[str, Any]] = None
    cost_distribution_summary: Optional[dict[str, Any]] = None


class IngestRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    provider: str = "openai"
    model: str = "gpt-4.1-mini"
    stream: bool = True
    task_type: str = "general"
    tenant_id: Optional[str] = None
    output_tokens: int
    ttft_ms: Optional[int] = None
    total_latency_ms: Optional[int] = None
    success: bool = True
    timeout: bool = False


class IngestResponse(BaseModel):
    id: int
    message: str = "ok"
    faiss_indexed: bool = True


class BatchIngestRequest(BaseModel):
    items: list[IngestRequest] = Field(..., min_length=1, max_length=200)


class BatchIngestResponse(BaseModel):
    accepted: int
    failed: int
    ids: list[int]
