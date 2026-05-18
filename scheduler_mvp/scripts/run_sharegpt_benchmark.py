#!/usr/bin/env python3
"""
ShareGPT 真实 trace 全链路 benchmark：Predictor + Scheduler QoS 对比。

无需 API key —— 使用真实 prompt 分布 + MockProvider 模拟拥塞执行延迟。

核心设计：MockProvider 开启 congestion_alpha，让同时并发的请求越多延迟越高。
naive 模式将所有请求一次性打到 provider，触发严重拥塞；
SageSched 通过双队列+双预算控制并发，short 走快速通道 → short P95 大幅降低。

流程：
1. 下载 ShareGPT 数据集（首次约 200MB，自动缓存）
2. 提取 prompt + output_tokens（真实分布）
3. 先 ingest 一批历史到 Predictor（建立检索基础）
4. 配置 MockProvider 拥塞参数（模拟真实 provider 过载行为）
5. 对比两种模式：
   - naive: 直接派发，无调度
   - scheduler: 双队列 + 双预算 + 事件驱动
6. 输出 QoS 指标对比（short P95、completion rate、makespan 等）

前提：Predictor (:8000) 和 Scheduler (:8010) 已启动：
  cd predictor && uvicorn app.main:app --port 8000
  cd scheduler_mvp && python scripts/run_local.py

用法：
  python scripts/run_sharegpt_benchmark.py
  python scripts/run_sharegpt_benchmark.py --total-requests 200 --seed-count 500
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SHAREGPT_URL = "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
CACHE_DIR = Path.home() / ".cache" / "sagesched"
CACHE_FILE = CACHE_DIR / "sharegpt_v3.json"

CONGESTED_CONFIG = {
    "mock": {
        "base_per_token_ms": 3.0,
        "congestion_alpha": 0.003,
        "threshold_tokens": 1500,
        "congestion_alpha_requests": 0.15,
        "threshold_requests": 5,
        "jitter_ms": 20,
    },
    "interactive_max_tokens": 1500,
    "heavy_max_tokens": 3500,
}


def download_sharegpt() -> Path:
    if CACHE_FILE.exists():
        print(f"  Using cached ShareGPT data: {CACHE_FILE}")
        return CACHE_FILE

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading ShareGPT dataset (~200MB)...")
    print(f"  URL: {SHAREGPT_URL}")
    urllib.request.urlretrieve(SHAREGPT_URL, str(CACHE_FILE))
    print(f"  Saved to: {CACHE_FILE}")
    return CACHE_FILE


@dataclass
class TraceEntry:
    prompt: str
    output_tokens: int
    task_type: str = "general"

    @property
    def bucket(self) -> str:
        if self.output_tokens <= 64:
            return "short"
        elif self.output_tokens <= 256:
            return "medium"
        elif self.output_tokens <= 1024:
            return "long"
        return "xlong"


def load_trace(path: Path, max_entries: int = 50000) -> List[TraceEntry]:
    print(f"  Loading ShareGPT data...")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries: List[TraceEntry] = []
    for conv in data:
        turns = conv.get("conversations", [])
        i = 0
        while i < len(turns) - 1:
            if turns[i].get("from") == "human" and turns[i + 1].get("from") == "gpt":
                prompt = turns[i].get("value", "").strip()
                response = turns[i + 1].get("value", "").strip()
                if len(prompt) > 10 and len(response) > 5:
                    output_tokens = max(1, len(response.split()) * 4 // 3)
                    entries.append(TraceEntry(
                        prompt=prompt[:2000],
                        output_tokens=min(output_tokens, 4096),
                    ))
                i += 2
            else:
                i += 1
        if len(entries) >= max_entries:
            break

    print(f"  Loaded {len(entries)} trace entries")

    buckets = defaultdict(int)
    for e in entries:
        buckets[e.bucket] += 1
    total = len(entries)
    print(f"  Distribution: " + ", ".join(
        f"{k}={v} ({v/total*100:.1f}%)" for k, v in sorted(buckets.items())
    ))

    return entries


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    w = k - lo
    return s[lo] * (1 - w) + s[hi] * w


def mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


async def seed_predictor(
    client: httpx.AsyncClient,
    predictor_url: str,
    entries: List[TraceEntry],
    concurrency: int = 4,
) -> int:
    sem = asyncio.Semaphore(concurrency)
    success = 0

    async def ingest_one(entry: TraceEntry) -> bool:
        body = {
            "prompt": entry.prompt,
            "output_tokens": entry.output_tokens,
            "prompt_tokens": max(1, len(entry.prompt.split()) * 4 // 3),
            "max_tokens": max(entry.output_tokens * 2, 512),
            "model": "gpt-4.1-mini",
            "task_type": entry.task_type,
            "success": True,
        }
        try:
            async with sem:
                r = await client.post(f"{predictor_url}/ingest", json=body)
            return r.status_code < 400
        except Exception:
            return False

    tasks = [ingest_one(e) for e in entries]
    results = await asyncio.gather(*tasks)
    success = sum(1 for r in results if r)
    errors = len(results) - success
    print(f"  Seeded predictor: {success} ok, {errors} errors")
    return success


async def configure_congestion(
    client: httpx.AsyncClient,
    scheduler_url: str,
) -> None:
    """Enable congestion simulation so overloaded naive dispatch gets penalized."""
    r = await client.post(f"{scheduler_url}/admin/config", json=CONGESTED_CONFIG)
    r.raise_for_status()
    resp = r.json()
    print(f"  Configured mock congestion: interactive_max={resp.get('interactive_max_tokens')}, "
          f"heavy_max={resp.get('heavy_max_tokens')}")


async def run_one_mode(
    client: httpx.AsyncClient,
    scheduler_url: str,
    entries: List[TraceEntry],
    *,
    naive: bool,
    seed: int,
    tick_ms: float,
    timeout_s: float,
    concurrency: int,
) -> Dict[str, Any]:
    mode_name = "naive" if naive else "scheduler"
    base = scheduler_url.rstrip("/")

    r = await client.post(f"{base}/reset")
    r.raise_for_status()

    await configure_congestion(client, base)

    sem = asyncio.Semaphore(concurrency)
    submit_times: Dict[str, float] = {}
    workload_classes: Dict[str, str] = {}

    async def submit_one(idx: int, entry: TraceEntry) -> str:
        cid = f"sgpt_{seed:04x}_{idx:06d}"
        body = {
            "prompt": entry.prompt,
            "max_tokens": max(entry.output_tokens * 2, 512),
            "temperature": 0.7,
            "stream": False,
            "task_type": entry.task_type,
            "naive": naive,
            "client_request_id": cid,
        }
        async with sem:
            resp = await client.post(f"{base}/submit", json=body)
        resp.raise_for_status()
        rid = resp.json()["request_id"]
        submit_times[rid] = time.time() * 1000
        workload_classes[rid] = entry.bucket
        return rid

    print(f"  [{mode_name}] Submitting {len(entries)} requests...")
    tasks = [submit_one(i, e) for i, e in enumerate(entries)]
    rids = await asyncio.gather(*tasks)
    print(f"  [{mode_name}] All submitted ({len(rids)}). Waiting for completion...")

    deadline = time.time() + timeout_s
    poll_count = 0
    while time.time() < deadline:
        statuses = await asyncio.gather(
            *[client.get(f"{base}/status/{rid}") for rid in rids]
        )
        n_done = sum(
            1 for s in statuses
            if s.status_code == 200 and s.json().get("status") in ("completed", "failed")
        )
        if n_done == len(rids):
            break
        if not naive:
            await client.post(f"{base}/tick")
        poll_count += 1
        if poll_count % 20 == 0:
            print(f"    [{mode_name}] progress: {n_done}/{len(rids)} completed...")
        await asyncio.sleep(tick_ms / 1000.0)

    er = await client.get(f"{base}/events", params={"limit": 100_000})
    er.raise_for_status()
    events = er.json().get("events", [])

    mr = await client.get(f"{base}/metrics")
    server_metrics = mr.json() if mr.status_code == 200 else {}

    dispatch_by_rid: Dict[str, float] = {}
    completion_by_rid: Dict[str, float] = {}
    for e in events:
        rid = e.get("request_id", "")
        if e["type"] == "dispatched" and rid not in dispatch_by_rid:
            dispatch_by_rid[rid] = float(e["ts_ms"])
        if e["type"] == "completed" and rid not in completion_by_rid:
            completion_by_rid[rid] = float(e["ts_ms"])

    total_lats: List[float] = []
    by_bucket: Dict[str, List[float]] = defaultdict(list)
    queue_delays: List[float] = []

    for rid in rids:
        st = submit_times.get(rid, 0)
        ct = completion_by_rid.get(rid)
        bk = workload_classes.get(rid, "medium")
        if ct is not None:
            lat = ct - st
            total_lats.append(lat)
            by_bucket[bk].append(lat)
        dt = dispatch_by_rid.get(rid)
        if dt is not None:
            queue_delays.append(dt - st)

    t_min = min(submit_times.values()) if submit_times else 0
    t_max = max(completion_by_rid.values()) if completion_by_rid else t_min
    makespan = t_max - t_min

    ev_counts = defaultdict(int)
    for e in events:
        ev_counts[e["type"]] += 1

    short_lats = by_bucket.get("short", [])
    heavy_lats = (by_bucket.get("medium", []) +
                  by_bucket.get("long", []) +
                  by_bucket.get("xlong", []))

    SLO = {"short": 2000, "medium": 5000, "long": 15000, "xlong": 60000}
    satisfied = 0
    for rid in rids:
        bk = workload_classes.get(rid, "medium")
        st = submit_times.get(rid, 0)
        ct = completion_by_rid.get(rid)
        if ct is not None and (ct - st) <= SLO.get(bk, 5000):
            satisfied += 1

    diag = {}
    try:
        dr = await client.get(f"{base}/mock/diagnostics")
        if dr.status_code == 200:
            d = dr.json()
            cfs = [s.get("congestion_factor", 1.0) for s in d.get("cf_series", []) if s.get("congestion_factor")]
            if cfs:
                diag = {
                    "congestion_factor_mean": round(mean(cfs), 4),
                    "congestion_factor_p95": round(pct(cfs, 95), 4),
                    "congestion_factor_max": round(max(cfs), 4),
                }
    except Exception:
        pass

    result = {
        "mode": mode_name,
        "total_requests": len(rids),
        "completed": len(total_lats),
        "completion_rate": round(len(total_lats) / max(1, len(rids)), 4),
        "deadline_satisfaction_rate": round(satisfied / max(1, len(rids)), 4),
        "makespan_ms": round(makespan, 1),
        "global": {
            "avg_latency_ms": round(mean(total_lats), 1),
            "p50_latency_ms": round(pct(total_lats, 50), 1),
            "p95_latency_ms": round(pct(total_lats, 95), 1),
            "p99_latency_ms": round(pct(total_lats, 99), 1),
            "avg_queue_delay_ms": round(mean(queue_delays), 1),
        },
        "short": {
            "count": len(short_lats),
            "avg_latency_ms": round(mean(short_lats), 1),
            "p50_latency_ms": round(pct(short_lats, 50), 1),
            "p95_latency_ms": round(pct(short_lats, 95), 1),
        },
        "heavy": {
            "count": len(heavy_lats),
            "avg_latency_ms": round(mean(heavy_lats), 1),
            "p50_latency_ms": round(pct(heavy_lats, 50), 1),
            "p95_latency_ms": round(pct(heavy_lats, 95), 1),
        },
        "by_bucket": {
            bk: {
                "count": len(lats),
                "avg_ms": round(mean(lats), 1),
                "p95_ms": round(pct(lats, 95), 1),
            }
            for bk, lats in sorted(by_bucket.items())
        },
        "congestion_diagnostics": diag,
        "events": dict(ev_counts),
    }

    print(f"  [{mode_name}] Done: completion={result['completion_rate']}, "
          f"short_p95={result['short']['p95_latency_ms']}ms, "
          f"heavy_p95={result['heavy']['p95_latency_ms']}ms, "
          f"makespan={result['makespan_ms']}ms")
    if diag:
        print(f"    congestion_factor: mean={diag.get('congestion_factor_mean')}, "
              f"p95={diag.get('congestion_factor_p95')}, max={diag.get('congestion_factor_max')}")

    return result


def print_comparison(naive: Dict, sched: Dict) -> None:
    print("\n" + "=" * 76)
    print("  ShareGPT Trace Benchmark — Naive vs SageSched (congested provider)")
    print("=" * 76)

    def row(label: str, n_val: Any, s_val: Any, unit: str = "", better: str = "lower"):
        n_str = f"{n_val}{unit}" if n_val is not None else "N/A"
        s_str = f"{s_val}{unit}" if s_val is not None else "N/A"
        if isinstance(n_val, (int, float)) and isinstance(s_val, (int, float)) and n_val != 0:
            if better == "lower":
                change = (s_val - n_val) / abs(n_val) * 100
                marker = "+" if change < 0 else " "
            else:
                change = (s_val - n_val) / abs(n_val) * 100
                marker = "+" if change > 0 else " "
            print(f"  {label:<38} {n_str:>12} {s_str:>12}  {marker}{change:+.1f}%")
        else:
            print(f"  {label:<38} {n_str:>12} {s_str:>12}")

    print(f"\n  {'Metric':<38} {'Naive':>12} {'SageSched':>12}  {'Change':>8}")
    print(f"  {'-'*38} {'-'*12} {'-'*12}  {'-'*8}")

    row("Completion Rate", naive["completion_rate"], sched["completion_rate"], "", "higher")
    row("Deadline Satisfaction Rate", naive["deadline_satisfaction_rate"], sched["deadline_satisfaction_rate"], "", "higher")
    row("Makespan", naive["makespan_ms"], sched["makespan_ms"], "ms")
    print()
    row("Global Avg Latency", naive["global"]["avg_latency_ms"], sched["global"]["avg_latency_ms"], "ms")
    row("Global P95 Latency", naive["global"]["p95_latency_ms"], sched["global"]["p95_latency_ms"], "ms")
    row("Global P99 Latency", naive["global"]["p99_latency_ms"], sched["global"]["p99_latency_ms"], "ms")
    row("Avg Queue Delay", naive["global"]["avg_queue_delay_ms"], sched["global"]["avg_queue_delay_ms"], "ms")
    print()
    row("Short Avg Latency", naive["short"]["avg_latency_ms"], sched["short"]["avg_latency_ms"], "ms")
    row("Short P95 Latency *", naive["short"]["p95_latency_ms"], sched["short"]["p95_latency_ms"], "ms")
    print()
    row("Heavy Avg Latency", naive["heavy"]["avg_latency_ms"], sched["heavy"]["avg_latency_ms"], "ms")
    row("Heavy P95 Latency", naive["heavy"]["p95_latency_ms"], sched["heavy"]["p95_latency_ms"], "ms")
    print()

    n_diag = naive.get("congestion_diagnostics", {})
    s_diag = sched.get("congestion_diagnostics", {})
    row("Congestion Factor Mean", n_diag.get("congestion_factor_mean"), s_diag.get("congestion_factor_mean"), "x")
    row("Congestion Factor P95", n_diag.get("congestion_factor_p95"), s_diag.get("congestion_factor_p95"), "x")
    row("Congestion Factor Max", n_diag.get("congestion_factor_max"), s_diag.get("congestion_factor_max"), "x")

    print(f"\n  * Short P95 is the primary QoS metric — scheduler protects interactive requests")
    print(f"    from heavy-workload congestion via dual-queue + dual-budget admission control.")
    print("=" * 76)


async def main_async(args: argparse.Namespace) -> None:
    print("=" * 76)
    print("  SageSched — ShareGPT Full-Pipeline Benchmark")
    print("  Real prompt distribution + Congestion-aware MockProvider")
    print("=" * 76)

    trace_path = download_sharegpt()
    all_entries = load_trace(trace_path, max_entries=args.seed_count + args.total_requests + 100)

    rng = random.Random(args.seed)
    rng.shuffle(all_entries)

    seed_entries = all_entries[:args.seed_count]
    test_entries = all_entries[args.seed_count:args.seed_count + args.total_requests]

    if len(test_entries) < args.total_requests:
        print(f"  Warning: only {len(test_entries)} test entries available "
              f"(requested {args.total_requests})")

    predictor_url = args.predictor_url.rstrip("/")
    scheduler_url = args.scheduler_url.rstrip("/")

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            hr = await client.get(f"{predictor_url}/health")
            assert hr.status_code == 200
        except Exception:
            print(f"\nERROR: Predictor not reachable at {predictor_url}")
            print("  Start it: cd predictor && uvicorn app.main:app --port 8000")
            sys.exit(1)

        try:
            hr = await client.get(f"{scheduler_url}/health")
            assert hr.status_code == 200
        except Exception:
            print(f"\nERROR: Scheduler not reachable at {scheduler_url}")
            print("  Start it: cd scheduler_mvp && python scripts/run_local.py")
            sys.exit(1)

        print(f"\n--- Phase 1: Seed Predictor ({len(seed_entries)} entries) ---")
        await seed_predictor(client, predictor_url, seed_entries, concurrency=args.concurrency)

        print(f"\n--- Phase 2: Naive Dispatch ({len(test_entries)} requests, congested) ---")
        naive_result = await run_one_mode(
            client, scheduler_url, test_entries,
            naive=True, seed=args.seed, tick_ms=args.tick_ms,
            timeout_s=args.timeout, concurrency=args.concurrency,
        )

        await asyncio.sleep(1.0)

        print(f"\n--- Phase 3: SageSched Scheduling ({len(test_entries)} requests, congested) ---")
        sched_result = await run_one_mode(
            client, scheduler_url, test_entries,
            naive=False, seed=args.seed, tick_ms=args.tick_ms,
            timeout_s=args.timeout, concurrency=args.concurrency,
        )

        print_comparison(naive_result, sched_result)

        report = {
            "benchmark": "sharegpt_trace_congested",
            "config": CONGESTED_CONFIG,
            "seed": args.seed,
            "seed_count": len(seed_entries),
            "test_count": len(test_entries),
            "naive": naive_result,
            "scheduler": sched_result,
        }

        out_path = args.out
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nFull report: {os.path.abspath(out_path)}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="ShareGPT trace benchmark: Naive vs SageSched (congested provider)"
    )
    p.add_argument("--predictor-url", default="http://127.0.0.1:8000")
    p.add_argument("--scheduler-url", default="http://127.0.0.1:8010")
    p.add_argument("--total-requests", type=int, default=150,
                   help="Number of test requests (default 150)")
    p.add_argument("--seed-count", type=int, default=300,
                   help="Number of entries to seed predictor (default 300)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tick-ms", type=float, default=50.0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", default="sharegpt_benchmark_results.json")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
