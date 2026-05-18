"""Lightweight prompt/config normalization for stabler retrieval and matching."""

from __future__ import annotations

import re
from dataclasses import dataclass

# UUID-like
_RE_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# ISO-like timestamps (date with optional time)
_RE_TS = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?\b"
)
# Long numeric request ids
_RE_LONG_NUM = re.compile(r"\brequest[_-]?id\s*[:=]\s*[\w-]+\b", re.I)
_RE_STANDALONE_LONG_ID = re.compile(r"\b(?:id|trace)[_-]?id\s*[:=]\s*[\w-]{8,}\b", re.I)


def normalize_prompt(prompt: str) -> str:
    """
    Trim, collapse whitespace, strip obvious volatile fields (UUID / timestamp-like).
    Keeps semantic content; intentionally conservative to avoid over-stripping code.
    """
    s = (prompt or "").strip()
    s = _RE_UUID.sub(" ", s)
    s = _RE_TS.sub(" ", s)
    s = _RE_LONG_NUM.sub(" ", s)
    s = _RE_STANDALONE_LONG_ID.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def temperature_bucket(temperature: float) -> float:
    """One-decimal bucket for stable neighbor matching."""
    return round(float(temperature), 1)


def max_tokens_bucket(max_tokens: int) -> int:
    """Bucket max_tokens to reduce sensitivity to tiny changes (powers of two cap)."""
    mt = int(max(1, max_tokens))
    # nearest step in coarse ladder
    steps = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    for s in steps:
        if mt <= s:
            return s
    return steps[-1]


@dataclass(frozen=True)
class ConfigSignature:
    temperature_bucket: float
    max_tokens_bucket: int
    stream: bool
    task_type: str
    provider: str
    model: str


def config_signature(
    *,
    temperature: float,
    max_tokens: int,
    stream: bool,
    task_type: str,
    provider: str,
    model: str,
) -> ConfigSignature:
    return ConfigSignature(
        temperature_bucket=temperature_bucket(temperature),
        max_tokens_bucket=max_tokens_bucket(max_tokens),
        stream=bool(stream),
        task_type=str(task_type or "general").strip().lower(),
        provider=str(provider or "").strip().lower(),
        model=str(model or "").strip().lower(),
    )


def config_match_score(req: ConfigSignature, row: dict) -> float:
    """
    Simple 0..1 overlap score for explainability (not trained).
    """
    score = 0.0
    n = 6.0
    if str(row.get("model", "")).strip().lower() == req.model:
        score += 1.0
    if str(row.get("task_type", "")).strip().lower() == req.task_type:
        score += 1.0
    if str(row.get("provider", "")).strip().lower() == req.provider:
        score += 1.0
    rt = temperature_bucket(float(row.get("temperature", 0.7)))
    if abs(rt - req.temperature_bucket) < 1e-6:
        score += 1.0
    rb = max_tokens_bucket(int(row.get("max_tokens", 512)))
    if rb == req.max_tokens_bucket:
        score += 1.0
    rs = bool(int(row.get("stream", 1))) if str(row.get("stream", "")).isdigit() else bool(
        row.get("stream", True)
    )
    if rs == req.stream:
        score += 1.0
    return score / n
