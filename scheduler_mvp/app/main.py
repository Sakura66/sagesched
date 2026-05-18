"""
调度服务 API：submit / tick / status / metrics。
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.scheduler.engine import SchedulerEngine
from settings import Settings, settings as default_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_engine: Optional[SchedulerEngine] = None


def get_engine() -> SchedulerEngine:
    assert _engine is not None
    return _engine


class SubmitBody(BaseModel):
    """与 predictor POST /predict 对齐。"""

    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    provider: str = "openai"
    model: str = "gpt-4.1-mini"
    stream: bool = True
    task_type: str = "general"
    naive: bool = False
    exp_workload_class: Optional[str] = Field(
        default=None,
        description="实验用：覆盖 predictor 桶与 p50/p90，使 short/medium/long/xlong 与 mock 一致",
    )
    client_request_id: Optional[str] = Field(
        default=None,
        description="可复现实验：固定 request_id（4~128，字母数字 _-）",
    )


class SubmitResponse(BaseModel):
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    cfg = default_settings
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=32)
    timeout = httpx.Timeout(120.0)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as http_client:
        _engine = SchedulerEngine(cfg, http_client)
        logger.info(
            "SchedulerEngine ready predictor=%s interactive_budget=%s heavy_budget=%s",
            cfg.predictor_base_url,
            cfg.interactive_inflight_tokens,
            cfg.heavy_inflight_tokens,
        )
        yield
        _engine = None


app = FastAPI(title="LLM Scheduler MVP", version="0.1.0", lifespan=lifespan)


@app.post("/submit", response_model=SubmitResponse)
async def submit(body: SubmitBody) -> SubmitResponse:
    try:
        data = body.model_dump()
        naive = bool(data.pop("naive", False))
        rid = await get_engine().submit(data, naive=naive)
        return SubmitResponse(request_id=rid)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("submit failed: %s", e)
        raise HTTPException(status_code=502, detail=f"predictor or enqueue failed: {e}") from e


@app.get("/status/{request_id}")
async def status(request_id: str) -> dict[str, Any]:
    s = get_engine().get_status(request_id)
    if s is None:
        raise HTTPException(status_code=404, detail="unknown request_id")
    return s


@app.post("/tick")
async def tick() -> dict[str, Any]:
    return await get_engine().tick()


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    return get_engine().metrics()


@app.get("/events")
async def events(limit: int = 100) -> dict[str, Any]:
    return {"events": get_engine().events_recent(limit)}


@app.post("/reset")
async def reset_state() -> dict[str, Any]:
    await get_engine().reset()
    return {"ok": True}


@app.post("/admin/config")
async def admin_config(body: dict[str, Any]) -> dict[str, Any]:
    return get_engine().apply_config(body)


@app.get("/mock/diagnostics")
async def mock_diagnostics() -> dict[str, Any]:
    return get_engine().get_mock_diagnostics()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
