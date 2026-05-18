"""Prompt token 计数：tiktoken 为主，未知模型时 fallback。"""

import logging
import re
from functools import lru_cache

import tiktoken

logger = logging.getLogger(__name__)

# 常见模型名片段 -> tiktoken 编码名
_MODEL_ENCODING_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"o1|o3|gpt-4o|gpt-5", re.I), "o200k_base"),
    (re.compile(r"gpt-4|gpt-3\.5|gpt-35|text-davinci", re.I), "cl100k_base"),
    (re.compile(r"claude|anthropic", re.I), "cl100k_base"),
    (re.compile(r"gemini|palm", re.I), "cl100k_base"),
]


def _encoding_name_for_model(model: str) -> str:
    for pattern, enc in _MODEL_ENCODING_HINTS:
        if pattern.search(model):
            return enc
    return "cl100k_base"


@lru_cache(maxsize=8)
def _get_encoding(name: str):
    try:
        return tiktoken.get_encoding(name)
    except Exception as e:
        logger.warning("Failed to load encoding %s: %s, using cl100k_base", name, e)
        return tiktoken.get_encoding("cl100k_base")


def count_prompt_tokens(prompt: str, model: str = "") -> tuple[int, str]:
    """
    返回 (token_count, encoding_used)。
    无法精确映射时使用 cl100k_base 并记录日志。
    """
    enc_name = _encoding_name_for_model(model or "gpt-4")
    enc = _get_encoding(enc_name)
    try:
        n = len(enc.encode(prompt))
    except Exception as e:
        logger.warning("tiktoken encode failed (%s), char/4 fallback", e)
        n = max(1, len(prompt) // 4)
        enc_name = "fallback_char_div_4"
    return n, enc_name
