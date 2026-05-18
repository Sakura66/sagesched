#!/usr/bin/env python3
"""
Deterministic tests for the Slowdown-Aware Unified Score function.

验证 A：公式实现正确
  - Test 1: 小请求刚到 vs 大请求等久 → 大请求 slowdown 更高 → score 更高
  - Test 2: short / medium / xlong 三请求 → score 排序符合预期
  - Test 3: 接近 deadline vs 不紧急 → urgency 提升优先级

验证 D：消融实验
  - 各 ablation flag 对 score 的影响可预期

运行: cd scheduler_mvp && .venv/bin/python -m pytest tests/test_unified_score.py -v
或:   cd scheduler_mvp && .venv/bin/python tests/test_unified_score.py
"""

from __future__ import annotations

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.scheduler.runtime_config import (
    compute_predicted_cost,
    compute_reference_cost,
    compute_unified_score,
)


def _score(
    waiting_ms: int,
    predicted_cost: int,
    ref_cost: float,
    deadline_at_ms: int = 0,
    now_ms: int = 10000,
    **kw,
) -> float:
    ns = float(predicted_cost) / max(1.0, ref_cost)
    return compute_unified_score(
        waiting_ms=waiting_ms,
        predicted_cost=predicted_cost,
        normalized_size=ns,
        deadline_at_ms=deadline_at_ms,
        now_ms=now_ms,
        **kw,
    )


def test_predicted_cost():
    assert compute_predicted_cost(100, 50) == 150
    assert compute_predicted_cost(0, 0) == 1
    assert compute_predicted_cost(50, 200) == 250


def test_reference_cost():
    assert compute_reference_cost([100, 200, 300]) == 200.0
    assert compute_reference_cost([]) == 500.0
    assert compute_reference_cost([42]) == 42.0
    v = compute_reference_cost([10, 20, 30, 40])
    assert 20.0 <= v <= 30.0


def test_1_small_new_vs_large_waited():
    """小请求刚到 vs 大请求等了 5 秒"""
    ref = 500.0
    small_cost = 100
    large_cost = 2000
    small_score = _score(waiting_ms=0, predicted_cost=small_cost, ref_cost=ref)
    large_score = _score(waiting_ms=5000, predicted_cost=large_cost, ref_cost=ref)
    print(f"  small(new) score = {small_score:.6f}")
    print(f"  large(5s)  score = {large_score:.6f}")
    assert large_score > small_score, (
        f"大请求等了 5s 应比刚到的小请求优先: large={large_score} small={small_score}"
    )


def test_1b_small_waited_vs_large_new():
    """小请求等了 500ms vs 大请求刚到 → 小请求 slowdown 更高"""
    ref = 500.0
    small_cost = 100
    large_cost = 2000
    small_score = _score(waiting_ms=500, predicted_cost=small_cost, ref_cost=ref)
    large_score = _score(waiting_ms=0, predicted_cost=large_cost, ref_cost=ref)
    print(f"  small(500ms) score = {small_score:.6f}")
    print(f"  large(new)   score = {large_score:.6f}")
    assert small_score > large_score, (
        f"小请求等了 500ms slowdown=5 应比刚到的大请求优先: small={small_score} large={large_score}"
    )


def test_2_three_requests_short_medium_xlong():
    """三请求均等 2s，验证 short 因 slowdown 更高而排最前"""
    ref = 500.0
    now = 10000
    short_cost = 80    # prompt + p50 for short
    medium_cost = 320  # prompt + p50 for medium
    xlong_cost = 2200  # prompt + p50 for xlong
    waiting = 2000

    s_short = _score(waiting_ms=waiting, predicted_cost=short_cost, ref_cost=ref, now_ms=now)
    s_medium = _score(waiting_ms=waiting, predicted_cost=medium_cost, ref_cost=ref, now_ms=now)
    s_xlong = _score(waiting_ms=waiting, predicted_cost=xlong_cost, ref_cost=ref, now_ms=now)
    print(f"  short  score = {s_short:.6f}  (slowdown={waiting/short_cost:.2f})")
    print(f"  medium score = {s_medium:.6f}  (slowdown={waiting/medium_cost:.2f})")
    print(f"  xlong  score = {s_xlong:.6f}  (slowdown={waiting/xlong_cost:.2f})")
    assert s_short > s_medium > s_xlong, (
        f"等待时间相同时，short slowdown 最大 → score 最高: {s_short}, {s_medium}, {s_xlong}"
    )


def test_3_urgency_near_deadline():
    """一个请求接近 deadline (slack < 0)，另一个不紧急 → urgency 提升优先级"""
    ref = 500.0
    now = 10000
    cost_a = 1000
    cost_b = 200

    deadline_tight = now + cost_a - 500  # slack = -500, 已过 deadline
    s_urgent = _score(
        waiting_ms=1000, predicted_cost=cost_a, ref_cost=ref,
        deadline_at_ms=deadline_tight, now_ms=now,
    )
    s_not_urgent = _score(
        waiting_ms=1000, predicted_cost=cost_b, ref_cost=ref,
        deadline_at_ms=0, now_ms=now,
    )
    s_no_deadline = _score(
        waiting_ms=1000, predicted_cost=cost_a, ref_cost=ref,
        deadline_at_ms=0, now_ms=now,
    )
    print(f"  urgent (slack<0)    score = {s_urgent:.6f}")
    print(f"  same cost no dl    score = {s_no_deadline:.6f}")
    print(f"  smaller not urgent score = {s_not_urgent:.6f}")
    assert s_urgent > s_no_deadline, (
        f"urgency 应提升 score: urgent={s_urgent} no_dl={s_no_deadline}"
    )


def test_3b_urgency_continuous():
    """urgency 应随 slack 减小而连续增大"""
    ref = 500.0
    now = 10000
    cost = 1000
    scores = []
    for dl_offset in [5000, 2000, 1000, 500, 0, -500, -2000]:
        deadline = now + cost + dl_offset
        s = _score(
            waiting_ms=500, predicted_cost=cost, ref_cost=ref,
            deadline_at_ms=deadline, now_ms=now,
        )
        scores.append((dl_offset, s))
    print("  deadline offset -> score:")
    for off, s in scores:
        print(f"    offset={off:+6d}ms  score={s:.6f}")
    for i in range(len(scores) - 1):
        assert scores[i][1] <= scores[i + 1][1] + 1e-9, (
            f"score 应随 deadline 收紧而单调递增: {scores[i]} vs {scores[i+1]}"
        )


def test_ablation_no_slowdown():
    """去掉 slowdown 后，等待时间不再影响 score"""
    ref = 500.0
    s0 = _score(waiting_ms=0, predicted_cost=100, ref_cost=ref, ablation_no_slowdown=True)
    s5 = _score(waiting_ms=5000, predicted_cost=100, ref_cost=ref, ablation_no_slowdown=True)
    assert abs(s0 - s5) < 1e-9, f"ablation: no_slowdown 后等待不影响: {s0} vs {s5}"


def test_ablation_no_size():
    """去掉 size 惩罚后，大请求不再被额外降低"""
    ref = 500.0
    s_big = _score(waiting_ms=0, predicted_cost=5000, ref_cost=ref, ablation_no_size=True)
    s_small = _score(waiting_ms=0, predicted_cost=50, ref_cost=ref, ablation_no_size=True)
    assert abs(s_big - s_small) < 1e-9, f"ablation: no_size 后大小不影响: {s_big} vs {s_small}"


def test_ablation_no_urgency():
    """去掉 urgency 后，deadline 不影响 score"""
    ref = 500.0
    now = 10000
    cost = 1000
    s_tight = _score(
        waiting_ms=500, predicted_cost=cost, ref_cost=ref,
        deadline_at_ms=now + cost - 2000, now_ms=now,
        ablation_no_urgency=True,
    )
    s_none = _score(
        waiting_ms=500, predicted_cost=cost, ref_cost=ref,
        deadline_at_ms=0, now_ms=now,
        ablation_no_urgency=True,
    )
    assert abs(s_tight - s_none) < 1e-9, (
        f"ablation: no_urgency 后 deadline 不影响: {s_tight} vs {s_none}"
    )


_ALL_TESTS = [
    test_predicted_cost,
    test_reference_cost,
    test_1_small_new_vs_large_waited,
    test_1b_small_waited_vs_large_new,
    test_2_three_requests_short_medium_xlong,
    test_3_urgency_near_deadline,
    test_3b_urgency_continuous,
    test_ablation_no_slowdown,
    test_ablation_no_size,
    test_ablation_no_urgency,
]


if __name__ == "__main__":
    passed = 0
    failed = 0
    for fn in _ALL_TESTS:
        name = fn.__name__
        try:
            print(f"\n--- {name} ---")
            fn()
            print(f"  PASSED")
            passed += 1
        except AssertionError as e:
            print(f"  FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed += 1
    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
