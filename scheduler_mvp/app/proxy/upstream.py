"""Upstream Registry - 管理用户配置的多个 LLM 上游服务。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

import httpx


@dataclass
class UpstreamConfig:
    """单个 upstream 的配置。"""
    name: str
    base_url: str
    headers: Dict[str, str] = field(default_factory=dict)
    timeout_ms: int = 120000
    max_concurrent: int = 100


class UpstreamRegistry:
    """用户配置的 upstream 注册中心。"""

    def __init__(self):
        self._upstreams: Dict[str, UpstreamConfig] = {}
        self._clients: Dict[str, httpx.AsyncClient] = {}
        self._default: Optional[str] = None

    def register(self, config: UpstreamConfig) -> None:
        """注册一个 upstream。"""
        self._upstreams[config.name] = config
        # 创建对应的 HTTP client
        self._clients[config.name] = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            headers=self._resolve_headers(config.headers),
            timeout=httpx.Timeout(config.timeout_ms / 1000.0),
        )

    def set_default(self, name: str) -> None:
        """设置默认 upstream。"""
        if name not in self._upstreams:
            raise ValueError(f"Unknown upstream: {name}")
        self._default = name

    def get_config(self, name: Optional[str] = None) -> UpstreamConfig:
        """获取 upstream 配置。"""
        target = name or self._default
        if not target or target not in self._upstreams:
            raise ValueError(f"Unknown upstream: {target}")
        return self._upstreams[target]

    def get_client(self, name: Optional[str] = None) -> httpx.AsyncClient:
        """获取 upstream 的 HTTP client。"""
        target = name or self._default
        if not target or target not in self._clients:
            raise ValueError(f"Unknown upstream: {target}")
        return self._clients[target]

    def list_upstreams(self) -> list[str]:
        """列出所有注册的 upstream。"""
        return list(self._upstreams.keys())

    def _resolve_headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        """解析环境变量引用，如 ${OPENAI_API_KEY}。"""
        result = {}
        pattern = re.compile(r"\$\{([^}]+)\}")
        for k, v in headers.items():
            match = pattern.fullmatch(v)
            if match:
                env_key = match.group(1)
                result[k] = os.environ.get(env_key, "")
            else:
                result[k] = v
        return result

    async def close(self) -> None:
        """关闭所有 clients。"""
        for client in self._clients.values():
            await client.aclose()
