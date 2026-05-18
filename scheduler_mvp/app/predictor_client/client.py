"""调用已有 Predictor HTTP API（POST /predict）。"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class PredictorClient:
    """复用外部 AsyncClient，避免高并发 submit 时每次新建连接打爆 predictor / 文件句柄。"""

    def __init__(self, base_url: str, http_client: httpx.AsyncClient) -> None:
        self._base = base_url.rstrip("/")
        self._client = http_client

    async def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base}/predict"
        r = await self._client.post(url, json=body)
        r.raise_for_status()
        data = r.json()
        logger.debug("predictor ok keys=%s", list(data.keys()))
        return data
