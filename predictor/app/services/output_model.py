"""
ML-based output token predictor: GradientBoosting quantile regression.

v2: 用模型的历史行为统计代替模型名编码。
    不编码 "model_name=gpt-5.4"，而是编码 "这个模型历史平均输出 2537 tokens"。
    新模型上线 → 用全局先验 → 10 条后自动收敛。
    模型迭代 → 统计自然漂移 → 预测自动跟随。

Features:
    - max_tokens (log + raw)
    - prompt_tokens (log + raw)
    - task_type (label encoded)
    - prompt_char_len
    - model_hist_mean: 该模型历史平均 output tokens
    - model_hist_p90: 该模型历史 P90 output tokens
    - model_hist_cv: 该模型输出的变异系数 (std/mean)
    - model_hist_n: 该模型历史样本数 (log)
"""

from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

logger = logging.getLogger(__name__)

_TASK_ENCODE = {
    "general": 0, "code": 1, "creative": 2, "summarize": 3,
    "math": 4, "translate": 5, "analysis": 6,
}

_MIN_TRAIN_SAMPLES = 30
_RETRAIN_INTERVAL = 20


def _encode_task(task_type: str) -> int:
    return _TASK_ENCODE.get(task_type.strip().lower(), -1)


class _ModelStats:
    """轻量级 per-model 运行统计（在线更新，不存历史明细）。"""

    __slots__ = ("n", "mean", "m2", "p90_buf", "max_val",
                 "latency_sum", "latency_n", "tokens_sum")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0       # Welford's online variance
        self.p90_buf: list[float] = []  # 保留最近 500 条用于估算 P90
        self.max_val = 0.0
        # 延迟统计：用于计算 ms_per_token
        self.latency_sum = 0.0
        self.latency_n = 0
        self.tokens_sum = 0.0

    def update(self, output_tokens: float, latency_ms: float = 0.0) -> None:
        self.n += 1
        delta = output_tokens - self.mean
        self.mean += delta / self.n
        delta2 = output_tokens - self.mean
        self.m2 += delta * delta2
        self.max_val = max(self.max_val, output_tokens)
        self.p90_buf.append(output_tokens)
        if len(self.p90_buf) > 500:
            self.p90_buf.pop(0)
        if latency_ms > 0 and output_tokens > 0:
            self.latency_sum += latency_ms
            self.latency_n += 1
            self.tokens_sum += output_tokens

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.n) if self.n > 1 else 0.0

    @property
    def cv(self) -> float:
        return self.std / self.mean if self.mean > 0 else 0.0

    @property
    def p90(self) -> float:
        if not self.p90_buf:
            return self.mean
        s = sorted(self.p90_buf)
        idx = int(len(s) * 0.9)
        return s[min(idx, len(s) - 1)]

    @property
    def ms_per_token(self) -> float:
        """平均每 token 的延迟 (ms)。用于预测延迟。"""
        if self.latency_n > 0 and self.tokens_sum > 0:
            return self.latency_sum / self.tokens_sum
        return 12.0  # 默认值 (保守估计)

    def predict_latency_ms(self, predicted_tokens: int) -> float:
        """预测延迟 = ms_per_token × predicted_tokens + overhead。"""
        overhead_ms = 400.0  # 网络 + 首 token 延迟
        return self.ms_per_token * predicted_tokens + overhead_ms

    def as_features(self) -> tuple[float, float, float, float]:
        """(mean, p90, cv, log1p(n))"""
        return (self.mean, self.p90, self.cv, math.log1p(self.n))


# 全局先验（还没见过该模型时用）
_GLOBAL_PRIOR = (1500.0, 3000.0, 0.5, 0.0)


def _featurize_single(
    max_tokens: int,
    task_type: str,
    prompt_tokens: int,
    prompt_char_len: int,
    model_stats: tuple[float, float, float, float],
) -> np.ndarray:
    m_mean, m_p90, m_cv, m_logn = model_stats
    return np.array([
        np.log1p(max_tokens),
        float(max_tokens),
        np.log1p(prompt_tokens),
        float(prompt_tokens),
        float(_encode_task(task_type)),
        float(prompt_char_len),
        # model behavior features (核心改进)
        m_mean,
        m_p90,
        m_cv,
        m_logn,
        # 交互：prompt_tokens / model_mean (相对长度)
        float(prompt_tokens) / max(m_mean, 1.0),
    ], dtype=np.float64)


_N_FEATURES = 11
_FEATURE_NAMES = [
    "log_max_tokens", "max_tokens", "log_prompt_tokens", "prompt_tokens",
    "task_type", "prompt_char_len",
    "model_hist_mean", "model_hist_p90", "model_hist_cv", "model_hist_logn",
    "prompt_to_model_ratio",
]


class OutputTokenModel:
    """
    Quantile regression with per-model running statistics as features.
    Thread-safe.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model_p50: Optional[GradientBoostingRegressor] = None
        self._model_p90: Optional[GradientBoostingRegressor] = None
        self._is_trained = False
        self._train_count = 0
        self._pending_count = 0

        # per-model 运行统计
        self._model_stats: dict[str, _ModelStats] = defaultdict(_ModelStats)
        self._global_stats = _ModelStats()

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def get_model_features(self, model: str) -> tuple[float, float, float, float]:
        """获取模型的行为特征。未见过的模型返回全局先验。"""
        ms = self._model_stats.get(model)
        if ms is not None and ms.n >= 5:
            return ms.as_features()
        # 冷启动：用全局统计或默认先验
        if self._global_stats.n >= 10:
            return self._global_stats.as_features()
        return _GLOBAL_PRIOR

    def update_model_stats(
        self, model: str, output_tokens: int, latency_ms: float = 0.0,
    ) -> None:
        """记录一条样本到 per-model 统计（不需要 retrain）。"""
        self._model_stats[model].update(float(output_tokens), latency_ms)
        self._global_stats.update(float(output_tokens), latency_ms)

    def predict_latency_ms(self, model: str, predicted_tokens: int) -> float:
        """预测该请求的正常延迟（用于拥塞检测基线）。"""
        ms = self._model_stats.get(model)
        if ms is not None and ms.latency_n >= 5:
            return ms.predict_latency_ms(predicted_tokens)
        if self._global_stats.latency_n >= 5:
            return self._global_stats.predict_latency_ms(predicted_tokens)
        # 冷启动默认：12ms/token + 400ms overhead
        return 12.0 * predicted_tokens + 400.0

    def train(self, rows: list[dict[str, Any]]) -> bool:
        if len(rows) < _MIN_TRAIN_SAMPLES:
            return False

        # 为训练数据构建累积统计（模拟在线更新顺序）
        train_stats: dict[str, _ModelStats] = defaultdict(_ModelStats)
        global_train = _ModelStats()

        X_list = []
        y_list = []

        for r in rows:
            model = str(r.get("model", "unknown"))
            output = float(r["output_tokens"])

            # 用当前已累积的统计作为特征（严格 causal）
            ms = train_stats.get(model)
            if ms is not None and ms.n >= 5:
                mf = ms.as_features()
            elif global_train.n >= 10:
                mf = global_train.as_features()
            else:
                mf = _GLOBAL_PRIOR

            X_list.append(_featurize_single(
                max_tokens=int(r.get("max_tokens", 512)),
                task_type=str(r.get("task_type", "general")),
                prompt_tokens=int(r.get("prompt_tokens", 0)),
                prompt_char_len=len(str(r.get("prompt", ""))),
                model_stats=mf,
            ))
            y_list.append(output)

            # 更新训练统计
            train_stats[model].update(output)
            global_train.update(output)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.float64)

        model_p50 = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, loss="quantile", alpha=0.5,
            learning_rate=0.05, subsample=0.8, min_samples_leaf=5, random_state=42,
        )
        model_p90 = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, loss="quantile", alpha=0.9,
            learning_rate=0.05, subsample=0.8, min_samples_leaf=5, random_state=42,
        )
        model_p50.fit(X, y)
        model_p90.fit(X, y)

        with self._lock:
            self._model_p50 = model_p50
            self._model_p90 = model_p90
            self._is_trained = True
            self._train_count = len(rows)
            self._pending_count = 0

        imp = dict(zip(_FEATURE_NAMES, np.round(model_p50.feature_importances_, 3)))
        logger.info("OutputTokenModel: trained on %d samples, importances=%s", len(rows), imp)
        return True

    def mark_new_sample(self) -> bool:
        with self._lock:
            self._pending_count += 1
            return self._pending_count >= _RETRAIN_INTERVAL

    def predict(
        self,
        max_tokens: int,
        task_type: str,
        prompt_tokens: int,
        prompt_char_len: int = 0,
        model: str = "",
    ) -> tuple[Optional[int], Optional[int]]:
        with self._lock:
            if not self._is_trained:
                return None, None
            m50 = self._model_p50
            m90 = self._model_p90

        mf = self.get_model_features(model)
        X = _featurize_single(
            max_tokens, task_type, prompt_tokens, prompt_char_len, mf,
        ).reshape(1, -1)
        p50 = max(1, int(round(m50.predict(X)[0])))
        p90 = max(p50, int(round(m90.predict(X)[0])))
        return p50, p90

    def to_dict(self) -> dict[str, Any]:
        model_info = {}
        for name, ms in self._model_stats.items():
            model_info[name] = {
                "n": ms.n, "mean": round(ms.mean, 1),
                "p90": round(ms.p90, 1), "cv": round(ms.cv, 3),
            }
        return {
            "is_trained": self._is_trained,
            "train_count": self._train_count,
            "pending_count": self._pending_count,
            "model_profiles": model_info,
        }
