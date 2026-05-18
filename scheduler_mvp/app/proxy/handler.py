"""Scheduling Proxy Handler - 核心代理处理逻辑。"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, Optional

import httpx
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from .scheduler import AcceptAllScheduler, ProxyRequest
from .upstream import UpstreamRegistry


class PredictorClient:
    """Predictor 客户端。"""

    def __init__(self, base_url: str, client: httpx.AsyncClient):
        self._base_url = base_url.rstrip("/")
        self._client = client

    async def predict(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """调用 predictor 获取预测。"""
        try:
            resp = await self._client.post(
                f"{self._base_url}/predict",
                json=body,
                timeout=10.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            # Fail-open: 预测失败时返回默认值
            return {
                "size_bucket": "medium",
                "risk_score": 0.5,
                "expected_output_tokens_p50": 256,
                "expected_output_tokens_p90": 512,
                "predicted_cost_p50": 50000,
                "confidence_score": 0.3,
                "fallback_level": "heuristic_prior",
                "debug_info": {"predictor_error": str(e)},
            }


class SchedulingProxyHandler:
    """
    调度代理处理器。

    核心流程：
    1. 解析请求，提取预测特征
    2. 调用 Predictor 获取预测
    3. 基于预测结果入队调度
    4. 等待调度派发
    5. 转发请求到 upstream
    6. 返回响应
    """

    # Hop-by-hop headers，不应转发
    HOP_BY_HOP = frozenset({
        "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
        "te", "trailers", "transfer-encoding", "upgrade", "host",
    })

    def __init__(
        self,
        upstreams: UpstreamRegistry,
        scheduler: AcceptAllScheduler,
        predictor: PredictorClient,
    ):
        self.upstreams = upstreams
        self.scheduler = scheduler
        self.predictor = predictor

    async def handle(self, request: Request) -> Response:
        """处理代理请求。"""
        start_time = time.time()

        # 1. 确定 upstream
        upstream_name = request.headers.get("X-Sched-Upstream")
        try:
            upstream_config = self.upstreams.get_config(upstream_name)
        except ValueError:
            return Response(
                content=json.dumps({"error": f"Unknown upstream: {upstream_name}"}),
                status_code=400,
                media_type="application/json",
            )

        # 2. 读取请求体
        raw_body = await request.body()
        try:
            body = json.loads(raw_body) if raw_body else {}
        except json.JSONDecodeError:
            body = {}

        # 3. 构建预测输入
        prediction_input = self._build_prediction_input(
            body=body,
            headers=request.headers,
            upstream_name=upstream_config.name,
        )

        # 4. 调用 Predictor 获取预测（核心！）
        prediction = await self.predictor.predict(prediction_input)

        # 5. 创建调度请求
        max_tokens = body.get("max_tokens", 256)  # 从请求中获取 max_tokens
        proxy_req = ProxyRequest(
            request_id=str(uuid.uuid4()),
            # 来自预测
            size_bucket=prediction.get("size_bucket", "medium"),
            risk_score=prediction.get("risk_score", 0.5),
            expected_output_p50=prediction.get("expected_output_tokens_p50", 256),
            expected_output_p90=prediction.get("expected_output_tokens_p90", 512),
            predicted_cost=prediction.get("predicted_cost_p50", 50000),
            confidence=prediction.get("confidence_score", 0.5),
            max_tokens=max_tokens,  # 用于调度分类
            # 转发信息
            upstream_name=upstream_config.name,
            method=request.method,
            path=self._get_forward_path(request),
            headers=self._filter_headers(dict(request.headers)),
            body=raw_body,
        )

        # 6. 入队（永不拒绝）
        await self.scheduler.enqueue(proxy_req)

        # 7. 等待调度完成（调度器会执行转发）
        # 注意：这里等待的是 completion_event，不是 dispatch_event
        # 这样调度器可以控制并发：只有在有空闲槽位时才会派发请求
        await self.scheduler.wait_for_completion(proxy_req)

        # 8. 检查是否有错误
        if proxy_req.error:
            return Response(
                content=json.dumps({"error": proxy_req.error}),
                status_code=502,
                media_type="application/json",
            )

        # 9. 获取响应
        response = proxy_req.response
        if response is None:
            return Response(
                content=json.dumps({"error": "No response from upstream"}),
                status_code=502,
                media_type="application/json",
            )

        # 10. 构建响应（添加调度元信息 header）
        total_time = (time.time() - start_time) * 1000
        queue_delay = proxy_req.dispatched_at_ms - proxy_req.enqueued_at_ms

        # 复制响应 headers（过滤掉 hop-by-hop 和需要重新计算的 headers）
        skip_headers = {"content-length", "transfer-encoding", "connection", "content-encoding"}
        response_headers = {
            k: v for k, v in response.headers.items()
            if k.lower() not in skip_headers
        }
        # 添加调度信息
        response_headers["X-Sched-Request-Id"] = proxy_req.request_id
        response_headers["X-Sched-Queue-Delay-Ms"] = str(queue_delay)
        response_headers["X-Sched-Total-Latency-Ms"] = str(int(total_time))
        response_headers["X-Sched-Size-Bucket"] = proxy_req.size_bucket
        response_headers["X-Sched-Predicted-Cost"] = str(proxy_req.predicted_cost)

        # 检查是否流式
        content_type = response.headers.get("content-type", "")
        is_streaming = "text/event-stream" in content_type or response.headers.get("transfer-encoding") == "chunked"

        if is_streaming:
            return StreamingResponse(
                content=response.aiter_bytes(),
                status_code=response.status_code,
                headers=response_headers,
                media_type=content_type,
            )
        else:
            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=response_headers,
                media_type=content_type,
            )

    async def _forward_request(self, req: ProxyRequest) -> httpx.Response:
        """转发请求到 upstream。"""
        client = self.upstreams.get_client(req.upstream_name)

        # 构建请求
        response = await client.request(
            method=req.method,
            url=req.path,
            headers=req.headers,
            content=req.body,
        )
        return response

    def _build_prediction_input(
        self,
        body: Dict[str, Any],
        headers,
        upstream_name: str,
    ) -> Dict[str, Any]:
        """构建预测输入。"""
        return {
            "prompt": self._extract_prompt(body),
            "max_tokens": body.get("max_tokens", 256),
            "temperature": body.get("temperature", 0.7),
            "model": body.get("model", "unknown"),
            "provider": upstream_name,
            "task_type": headers.get("X-Sched-Task-Type", "general"),
            "tenant_id": headers.get("X-Sched-Tenant-Id"),
            "stream": body.get("stream", False),
        }

    def _extract_prompt(self, body: Dict[str, Any]) -> str:
        """从不同格式的请求中提取 prompt。"""
        # OpenAI / vLLM: messages 格式
        if "messages" in body:
            parts = []
            # Anthropic 的 system 字段
            if "system" in body:
                parts.append(str(body["system"]))
            for msg in body.get("messages", []):
                content = msg.get("content", "")
                if isinstance(content, list):
                    # 多模态内容
                    content = " ".join(
                        c.get("text", "") for c in content
                        if isinstance(c, dict) and c.get("type") == "text"
                    )
                parts.append(str(content))
            return "\n".join(parts)

        # Ollama / 简单格式
        if "prompt" in body:
            return str(body["prompt"])

        # Anthropic messages 格式
        if "messages" in body:
            return "\n".join(
                str(m.get("content", "")) for m in body["messages"]
            )

        # 兜底
        return json.dumps(body)[:2000]

    def _filter_headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        """过滤 hop-by-hop headers。"""
        return {
            k: v for k, v in headers.items()
            if k.lower() not in self.HOP_BY_HOP
            and not k.lower().startswith("x-sched-")  # 移除调度相关 headers
        }

    def _get_forward_path(self, request: Request) -> str:
        """获取转发路径。

        将代理路径转换为 upstream 路径：
        - /v1/chat/completions -> /chat/completions (OpenAI 兼容)
        - /api/generate -> /generate (Ollama 兼容)
        """
        path = request.url.path
        # 移除代理前缀（如 /upstream/openai）
        if path.startswith("/upstream/"):
            parts = path.split("/", 3)
            if len(parts) >= 4:
                path = "/" + parts[3]

        # 移除 /v1 前缀（因为 upstream base_url 通常已经包含版本号）
        if path.startswith("/v1/"):
            path = "/" + path[4:]  # /v1/chat/completions -> /chat/completions

        # 移除 /api 前缀（Ollama 格式）
        if path.startswith("/api/"):
            path = "/" + path[5:]  # /api/generate -> /generate

        return path
