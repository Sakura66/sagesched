"""LLM Scheduling Proxy - FastAPI 应用。"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .handler import PredictorClient, SchedulingProxyHandler
from .scheduler import AcceptAllScheduler, FairQueueingScheduler
from .upstream import UpstreamConfig, UpstreamRegistry


# ============================================================================
# 配置模型
# ============================================================================

class UpstreamConfigInput(BaseModel):
    name: str
    base_url: str
    headers: Dict[str, str] = {}
    timeout_ms: int = 120000
    max_concurrent: int = 100


class UpstreamsConfig(BaseModel):
    upstreams: List[UpstreamConfigInput]
    default_upstream: Optional[str] = None


class SchedulerConfigInput(BaseModel):
    max_concurrent: int = 100


class PredictorConfigInput(BaseModel):
    enabled: bool = True
    endpoint: str = "http://127.0.0.1:8000"


# ============================================================================
# 全局状态
# ============================================================================

class ProxyState:
    def __init__(self):
        self.upstreams: Optional[UpstreamRegistry] = None
        self.scheduler: Optional[AcceptAllScheduler] = None
        self.handler: Optional[SchedulingProxyHandler] = None
        self.predictor: Optional[PredictorClient] = None
        self.http_client: Optional[httpx.AsyncClient] = None
        self.dispatch_task: Optional[asyncio.Task] = None


state = ProxyState()


# ============================================================================
# 生命周期
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    state.http_client = httpx.AsyncClient(timeout=120.0)
    state.upstreams = UpstreamRegistry()

    # 根据环境变量选择调度器类型
    # SCHEDULER_TYPE: "short_priority" (默认) 或 "fair_queuing"
    scheduler_type = os.environ.get("SCHEDULER_TYPE", "short_priority")
    if scheduler_type == "fair_queuing":
        state.scheduler = FairQueueingScheduler()
        print(f"Using Fair Queuing Scheduler")
    else:
        state.scheduler = AcceptAllScheduler()
        print(f"Using Short-Priority Scheduler (AcceptAllScheduler)")

    # 默认 predictor
    predictor_url = os.environ.get("PREDICTOR_BASE_URL", "http://127.0.0.1:8000")
    state.predictor = PredictorClient(predictor_url, state.http_client)

    state.handler = SchedulingProxyHandler(
        upstreams=state.upstreams,
        scheduler=state.scheduler,
        predictor=state.predictor,
    )

    # 启动调度循环（使用真正的转发函数）
    state.dispatch_task = asyncio.create_task(
        state.scheduler.dispatch_loop(forward_fn=_real_forward)
    )

    print(f"Scheduling Proxy started. Predictor: {predictor_url}, Scheduler: {scheduler_type}")

    yield

    # Shutdown
    if state.dispatch_task:
        state.dispatch_task.cancel()
    if state.upstreams:
        await state.upstreams.close()
    if state.http_client:
        await state.http_client.aclose()


async def _real_forward(req):
    """真正的转发函数，由调度器调用。"""
    if not state.upstreams:
        raise RuntimeError("Upstreams not initialized")

    client = state.upstreams.get_client(req.upstream_name)

    # 执行转发
    response = await client.request(
        method=req.method,
        url=req.path,
        headers=req.headers,
        content=req.body,
    )
    return response


# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="LLM Scheduling Proxy",
    description="模型无关的 LLM 调度代理",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================================
# 管理接口
# ============================================================================

@app.get("/admin/health")
async def health():
    """健康检查。"""
    return {
        "status": "ok",
        "upstreams": state.upstreams.list_upstreams() if state.upstreams else [],
        "scheduler": state.scheduler.get_metrics() if state.scheduler else {},
    }


@app.post("/admin/upstreams")
async def configure_upstreams(config: UpstreamsConfig):
    """配置 upstreams。"""
    for up in config.upstreams:
        state.upstreams.register(UpstreamConfig(
            name=up.name,
            base_url=up.base_url,
            headers=up.headers,
            timeout_ms=up.timeout_ms,
            max_concurrent=up.max_concurrent,
        ))

    if config.default_upstream:
        state.upstreams.set_default(config.default_upstream)
    elif config.upstreams:
        state.upstreams.set_default(config.upstreams[0].name)

    return {
        "status": "ok",
        "registered": [u.name for u in config.upstreams],
        "default": config.default_upstream or (config.upstreams[0].name if config.upstreams else None),
    }


@app.post("/admin/predictor")
async def configure_predictor(config: PredictorConfigInput):
    """配置 predictor。"""
    state.predictor = PredictorClient(config.endpoint, state.http_client)
    state.handler = SchedulingProxyHandler(
        upstreams=state.upstreams,
        scheduler=state.scheduler,
        predictor=state.predictor,
    )
    return {"status": "ok", "endpoint": config.endpoint}


@app.get("/admin/metrics")
async def get_metrics():
    """获取调度器指标。"""
    return state.scheduler.get_metrics() if state.scheduler else {}


@app.get("/admin/status/{request_id}")
async def get_request_status(request_id: str):
    """查询请求状态。"""
    if not state.scheduler:
        raise HTTPException(status_code=500, detail="Scheduler not initialized")

    req = state.scheduler.get_status(request_id)
    if not req:
        raise HTTPException(status_code=404, detail="Request not found")

    return {
        "request_id": req.request_id,
        "status": req.status.value,
        "size_bucket": req.size_bucket,
        "enqueued_at_ms": req.enqueued_at_ms,
        "dispatched_at_ms": req.dispatched_at_ms,
        "completed_at_ms": req.completed_at_ms,
        "queue_delay_ms": req.dispatched_at_ms - req.enqueued_at_ms if req.dispatched_at_ms else None,
        "error": req.error,
    }


# ============================================================================
# 代理接口（核心）
# ============================================================================

@app.api_route(
    "/v1/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def proxy_handler_v1(request: Request, path: str):
    """OpenAI 兼容路径的代理。"""
    if not state.handler:
        raise HTTPException(status_code=500, detail="Proxy not initialized")

    if not state.upstreams.list_upstreams():
        raise HTTPException(
            status_code=400,
            detail="No upstreams configured. POST /admin/upstreams first.",
        )

    return await state.handler.handle(request)


@app.api_route(
    "/api/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def proxy_handler_api(request: Request, path: str):
    """Ollama 等 /api 路径的代理。"""
    if not state.handler:
        raise HTTPException(status_code=500, detail="Proxy not initialized")

    if not state.upstreams.list_upstreams():
        raise HTTPException(
            status_code=400,
            detail="No upstreams configured. POST /admin/upstreams first.",
        )

    return await state.handler.handle(request)


# ============================================================================
# 启动入口
# ============================================================================

def run():
    import uvicorn
    host = os.environ.get("PROXY_HOST", "0.0.0.0")
    port = int(os.environ.get("PROXY_PORT", "8020"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run()
