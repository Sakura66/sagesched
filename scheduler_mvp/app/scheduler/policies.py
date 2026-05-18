"""
历史常量（兼容引用）。运行时可调策略已迁至 app/scheduler/runtime_config.py，
并由 SchedulerRuntimeParams + /admin/config 控制。
"""

# 队列划分：heavy 若 bucket 为 long/xlong 或 risk >= 阈值
RISK_HEAVY_THRESHOLD: float = 0.6
HEAVY_BUCKETS = frozenset({"long", "xlong"})

# 饥饿：heavy 等待超过该时间则 promoted
STARVATION_WAIT_MS: int = 1500

# micro-delay（仅 heavy）：long / xlong；纯 risk 抬升的 heavy 用 long 档延迟
MICRO_DELAY_LONG_MS: int = 30
MICRO_DELAY_XLONG_MS: int = 80


def is_heavy_queue(bucket: str, risk_score: float) -> bool:
    if bucket in HEAVY_BUCKETS:
        return True
    if risk_score >= RISK_HEAVY_THRESHOLD:
        return True
    return False


def is_interactive_queue(bucket: str, risk_score: float) -> bool:
    return not is_heavy_queue(bucket, risk_score)


def micro_delay_ms_for_heavy(bucket: str) -> int:
    if bucket == "xlong":
        return MICRO_DELAY_XLONG_MS
    return MICRO_DELAY_LONG_MS
