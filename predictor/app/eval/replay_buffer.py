"""严格 replay：在内存中按 id 累积历史，接口兼容 WorkloadPredictor.get_rows_by_ids。"""

from __future__ import annotations

from typing import Any


class IncrementalHistoryBuffer:
    """仅实现 predictor 所需的 `get_rows_by_ids`。"""

    def __init__(self) -> None:
        self._rows: dict[int, dict[str, Any]] = {}
        self._next_id: int = 1

    def get_rows_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in ids:
            r = self._rows.get(int(i))
            if r is not None:
                out.append(r)
        return out

    def add_from_sample(self, row: dict[str, Any]) -> int:
        """
        将评估样本（CSV/SQLite 行 dict）转为与 DB 一致的行并分配 id。
        """
        rid = self._next_id
        self._next_id += 1
        stream_val = row.get("stream", True)
        if isinstance(stream_val, str):
            stream_b = stream_val.lower() in ("1", "true", "yes")
        else:
            stream_b = bool(stream_val)

        self._rows[rid] = {
            "id": rid,
            "prompt": str(row["prompt"]),
            "prompt_hash": row.get("prompt_hash") or "",
            "prompt_tokens": int(row.get("prompt_tokens", 0)),
            "max_tokens": int(row.get("max_tokens", 512)),
            "temperature": float(row.get("temperature", 0.7)),
            "provider": str(row.get("provider", "openai")),
            "model": str(row.get("model", "gpt-4.1-mini")),
            "stream": 1 if stream_b else 0,
            "task_type": str(row.get("task_type", "general")),
            "tenant_id": row.get("tenant_id"),
            "output_tokens": int(row["output_tokens"]),
            "ttft_ms": row.get("ttft_ms"),
            "total_latency_ms": row.get("total_latency_ms"),
            "success": bool(row.get("success", True)),
            "timeout": bool(row.get("timeout", False)),
        }
        return rid
