#!/usr/bin/env python3
"""
混合负载压测：burst 或分波提交 → scheduler 定时 tick 或 naive 立即派发 → 汇总指标。
每次运行前默认 POST /reset，保证状态干净。可复现：固定 seed + client_request_id。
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
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
import tiktoken

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _pct(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    k = (n - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    w = k - lo
    return float(sorted_vals[lo] * (1 - w) + sorted_vals[hi] * w)


def _mean(xs: List[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


GT_KEYS = (
    "actual_path_type",
    "actual_bucket_group",
    "entered_queue",
    "waited_for_tick_ms",
    "dispatch_trigger_source",
    "scheduler_mode_at_decision",
    "scheduler_mode_at_enqueue",
    "provider_level_at_enqueue",
    "provider_inflight_requests_at_dispatch",
    "provider_inflight_tokens_at_dispatch",
    "provider_congestion_factor_at_dispatch",
    "provider_normalized_load",
    "provider_level_at_signal",
    "heavy_floor_triggered",
    "heavy_floor_trigger_reason",
    "short_scheduled_reason",
    "predicted_cost",
    "dispatch_score",
    "slowdown_at_dispatch",
    "normalized_size_at_dispatch",
    "urgency_at_dispatch",
    "waiting_at_dispatch_ms",
)


def _is_direct_actual_path(apt: Any) -> bool:
    s = str(apt or "")
    return s == "direct" or s.endswith("_direct")


def aggregate_ground_truth(per_request: List[Dict[str, Any]]) -> Dict[str, Any]:
    buckets: set[str] = set()
    for row in per_request:
        b = str(row.get("size_bucket") or "")
        if b:
            buckets.add(b)
    direct_ratio: Dict[str, float] = {}
    enter_ratio: Dict[str, float] = {}
    avg_wait_tick: Dict[str, float] = {}
    for b in sorted(buckets):
        rows = [r for r in per_request if str(r.get("size_bucket")) == b]
        if not rows:
            continue
        n = len(rows)
        d = sum(1 for r in rows if _is_direct_actual_path(r.get("actual_path_type")))
        eq = sum(1 for r in rows if r.get("entered_queue") is True)
        wt = [
            float(r["waited_for_tick_ms"])
            for r in rows
            if r.get("waited_for_tick_ms") is not None
        ]
        direct_ratio[b] = round(d / n, 6) if n else 0.0
        enter_ratio[b] = round(eq / n, 6) if n else 0.0
        avg_wait_tick[b] = round(_mean(wt), 4) if wt else 0.0
    trig: Dict[str, int] = defaultdict(int)
    apt_count: Dict[str, int] = defaultdict(int)
    cfs: List[float] = []
    for r in per_request:
        t = str(r.get("dispatch_trigger_source") or "")
        if t:
            trig[t] += 1
        a = str(r.get("actual_path_type") or "")
        if a:
            apt_count[a] += 1
        cf = r.get("provider_congestion_factor_at_dispatch")
        if cf is not None:
            cfs.append(float(cf))
    cf_summary: Dict[str, float] = {}
    if cfs:
        s = sorted(cfs)
        cf_summary = {
            "min": round(min(cfs), 6),
            "max": round(max(cfs), 6),
            "mean": round(_mean(cfs), 6),
            "p50": round(_pct(s, 50), 6),
        }
    return {
        "direct_path_ratio_by_bucket": direct_ratio,
        "entered_queue_ratio_by_bucket": enter_ratio,
        "avg_waited_for_tick_ms_by_bucket": avg_wait_tick,
        "dispatch_trigger_source_count": dict(trig),
        "actual_path_type_count": dict(apt_count),
        "provider_congestion_factor_at_dispatch_summary": cf_summary,
    }


def aggregate_quota_path_metrics(
    per_request: List[Dict[str, Any]], server_metrics: Dict[str, Any]
) -> Dict[str, Any]:
    short_rows = [r for r in per_request if r.get("workload_class") == "short"]
    n_short = len(short_rows)
    n_sd = sum(
        1 for r in short_rows if r.get("actual_path_type") == "short_direct"
    )
    n_ss = sum(
        1 for r in short_rows if r.get("actual_path_type") == "short_scheduled"
    )
    lat_sd = sorted(
        float(r["total_latency_ms"])
        for r in short_rows
        if r.get("actual_path_type") == "short_direct"
        and r.get("total_latency_ms") is not None
    )
    lat_ss = sorted(
        float(r["total_latency_ms"])
        for r in short_rows
        if r.get("actual_path_type") == "short_scheduled"
        and r.get("total_latency_ms") is not None
    )
    qd_sched = sorted(
        float(r["queue_delay_ms"])
        for r in per_request
        if r.get("entered_queue") is True
        and r.get("queue_delay_ms") is not None
    )
    quota = (server_metrics.get("dispatch_diagnostics") or {}).get("quota") or {}
    dispatched = int(server_metrics.get("dispatched_count") or 0)
    sched_total = int(quota.get("scheduler_path_dispatch_total") or 0)
    share = float(sched_total) / float(max(1, dispatched))
    tiered = server_metrics.get("tiered_scheduler") or {}
    cg = server_metrics.get("completion_guarantee") or {}
    return {
        "short_direct_ratio": round(n_sd / max(1, n_short), 6),
        "short_scheduled_ratio": round(n_ss / max(1, n_short), 6),
        "short_direct_inflight_peak": quota.get("direct_short_inflight_peak"),
        "short_direct_p95_ms": round(_pct(lat_sd, 95), 4) if lat_sd else 0.0,
        "short_scheduled_p95_ms": round(_pct(lat_ss, 95), 4) if lat_ss else 0.0,
        "scheduler_dispatch_share": round(share, 6),
        "heavy_floor_trigger_count": quota.get("heavy_floor_trigger_total", 0),
        "heavy_floor_trigger_reason_count": dict(
            quota.get("heavy_floor_reason_counts") or {}
        ),
        "oldest_scheduler_queue_age_p95_ms": quota.get(
            "oldest_scheduler_queue_age_p95_ms", 0.0
        ),
        "scheduler_wait_time_p95_ms": round(_pct(qd_sched, 95), 4)
        if qd_sched
        else 0.0,
        "queue_length_by_bucket": tiered.get("queue_length_by_bucket"),
        "queue_age_p95_by_bucket": tiered.get("queue_age_p95_by_bucket"),
        "inflight_distribution_by_bucket": tiered.get("inflight_distribution_by_bucket"),
        "scheduler_dispatch_share_by_bucket": tiered.get(
            "scheduler_dispatch_share_by_bucket"
        ),
        "scheduler_dispatch_count_by_bucket": tiered.get(
            "scheduler_dispatch_count_by_bucket"
        ),
        "age_based_promotions_count": tiered.get("age_based_promotions_count"),
        "tier_config": tiered.get("tier_config"),
        "completion_guarantee": {
            "submitted_total": cg.get("submitted_total"),
            "completion_rate": cg.get("completion_rate"),
            "unfinished_request_count": cg.get("unfinished_request_count"),
            "deadline_override_count": cg.get("deadline_override_count"),
            "deadline_violation_count": cg.get("deadline_violation_count"),
            "timeout_count_by_bucket": cg.get("timeout_count_by_bucket"),
            "deadline_completion_enabled": cg.get("deadline_completion_enabled"),
            "deadline_aware_scheduling_enabled": cg.get(
                "deadline_aware_scheduling_enabled"
            ),
        },
        "urgency_score_distribution": tiered.get("urgency_score_distribution"),
        "xlong_dispatch_share": tiered.get("xlong_dispatch_share"),
        "xlong_queue_age_p95_ms": tiered.get("xlong_queue_age_p95_ms"),
            "partition": server_metrics.get("partition"),
            "true_capacity": server_metrics.get("true_capacity"),
            "strict_partition": server_metrics.get("strict_partition"),
            "drr_fair": server_metrics.get("drr_fair"),
            "adaptive_drr": server_metrics.get("adaptive_drr"),
            "overload_controller": server_metrics.get("overload_controller"),
        }


def make_prompt_target_tokens(enc: tiktoken.Encoding, target: int) -> str:
    chunk = "hello "
    s = ""
    while len(enc.encode(s)) < target:
        s += chunk
    while len(enc.encode(s)) > target and s:
        s = s[: max(0, len(s) - len(chunk))]
    if not s:
        s = "hi"
    return s


@dataclass
class ReqMeta:
    request_id: str = ""
    workload_class: str = ""
    submit_time_ms: float = 0.0
    dispatch_time_ms: Optional[float] = None
    completion_time_ms: Optional[float] = None
    queue_type: str = ""
    promoted: bool = False
    size_bucket: str = ""
    output_tokens: Optional[int] = None
    queue_delay_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None


def split_workload_counts(total: int, mode: str) -> Tuple[int, int, int, int]:
    if mode == "balanced":
        w = (0.5, 0.25, 0.15, 0.10)
    elif mode == "short_heavy_mix":
        w = (0.70, 0.20, 0.08, 0.02)
    elif mode == "heavy_dominated":
        w = (0.20, 0.20, 0.30, 0.30)
    elif mode == "bursty":
        w = (0.5, 0.25, 0.15, 0.10)
    elif mode == "sharegpt_real":
        # Real distribution from ShareGPT-English dataset (388k responses)
        # short ≤64: 12.2%, medium 65-256: 41.9%, long 257-1024: 46.0%, xlong >1024: ~0%
        w = (0.122, 0.419, 0.459, 0.0)
    else:
        raise ValueError(f"unknown workload mode: {mode}")
    ssum = sum(w)
    raw = [total * x / ssum for x in w]
    parts = [int(x) for x in raw]
    rem = total - sum(parts)
    i = 0
    while rem > 0:
        parts[i % 4] += 1
        rem -= 1
        i += 1
    return tuple(parts)


# max_tokens 与 API 对齐；exp_workload_class 会覆盖 profile 与桶
_MAX_TOK_BY_CLASS = {"short": 64, "medium": 256, "long": 1024, "xlong": 3000}


def build_workloads(
    enc: tiktoken.Encoding,
    rng: random.Random,
    n_short: int,
    n_medium: int,
    n_long: int,
    n_xlong: int,
) -> List[Tuple[str, int, str]]:
    out: List[Tuple[str, int, str]] = []
    for _ in range(n_short):
        pt = rng.randint(20, 80)
        out.append(
            (make_prompt_target_tokens(enc, pt), _MAX_TOK_BY_CLASS["short"], "short")
        )
    for _ in range(n_medium):
        pt = rng.randint(80, 200)
        out.append(
            (make_prompt_target_tokens(enc, pt), _MAX_TOK_BY_CLASS["medium"], "medium")
        )
    for _ in range(n_long):
        pt = rng.randint(200, 600)
        out.append(
            (make_prompt_target_tokens(enc, pt), _MAX_TOK_BY_CLASS["long"], "long")
        )
    for _ in range(n_xlong):
        pt = rng.randint(400, 1200)
        out.append(
            (make_prompt_target_tokens(enc, pt), _MAX_TOK_BY_CLASS["xlong"], "xlong")
        )
    rng.shuffle(out)
    return out


def parse_event_times(
    events: List[Dict[str, Any]],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Any]]:
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_id[e["request_id"]].append(e)
    dispatch: Dict[str, float] = {}
    completion: Dict[str, float] = {}
    comp_detail: Dict[str, Any] = {}
    for rid, evs in by_id.items():
        evs.sort(key=lambda x: x["ts_ms"])
        for e in evs:
            t = e["type"]
            if t == "dispatched" and rid not in dispatch:
                dispatch[rid] = float(e["ts_ms"])
            if t == "completed":
                completion[rid] = float(e["ts_ms"])
                comp_detail[rid] = e.get("detail") or {}
            if t == "failed" and rid not in completion:
                completion[rid] = float(e["ts_ms"])
                comp_detail[rid] = e.get("detail") or {}
    return dispatch, completion, comp_detail


def _http_error_detail(r: httpx.Response) -> str:
    try:
        return r.text[:2000]
    except Exception:
        return ""


def count_event_types(events: List[Dict[str, Any]]) -> Dict[str, int]:
    c: Dict[str, int] = defaultdict(int)
    for e in events:
        c[str(e["type"])] += 1
    return dict(c)


async def post_reset(client: httpx.AsyncClient, base: str) -> None:
    r = await client.post(f"{base}/reset")
    if r.status_code == 404:
        port_hint = ""
        if ":8000" in base or base.rstrip("/").endswith(":8000"):
            port_hint = (
                " 你当前 base 含 :8000，多半是 **predictor** 端口；调度器默认是 **8010**（SCHEDULER_BASE_URL）。\n"
            )
        raise RuntimeError(
            "POST /reset 返回 404：当前连到的进程里没有该路由。\n"
            + port_hint
            + " 请：1) 确认 `python scripts/run_local.py` 已用**本仓库最新代码**启动且未挂错应用；"
            "2) 重启调度进程后再跑压测。\n"
            " 若暂时无法升级调度服务，可加 `--no-reset`（events 可能被历史污染）。\n"
            f" 详情: {_http_error_detail(r)[:800]}"
        )
    if r.status_code >= 400:
        raise RuntimeError(f"POST /reset failed {r.status_code}: {_http_error_detail(r)}")
    r.raise_for_status()


def _group_lat_qd(
    by_rid: Dict[str, ReqMeta], pred
) -> Tuple[List[float], List[float]]:
    lat, qd = [], []
    for m in by_rid.values():
        if pred(m):
            if m.total_latency_ms is not None:
                lat.append(m.total_latency_ms)
            if m.queue_delay_ms is not None:
                qd.append(m.queue_delay_ms)
    return lat, qd


SLO_DEADLINE_MS = {"short": 2000, "medium": 5000, "long": 15000, "xlong": 60000}


def _aggregate_slo(per_request: List[Dict[str, Any]], makespan_ms: float) -> Dict[str, Any]:
    total = len(per_request)
    completed = sum(1 for r in per_request if r.get("total_latency_ms") is not None)
    rejected = sum(1 for r in per_request if r.get("total_latency_ms") is None)
    satisfied = 0
    by_bucket: Dict[str, Dict[str, int]] = {}
    for r in per_request:
        bk = str(r.get("workload_class") or r.get("size_bucket") or "medium")
        deadline = SLO_DEADLINE_MS.get(bk, 5000)
        lat = r.get("total_latency_ms")
        bk_d = by_bucket.setdefault(bk, {"total": 0, "completed": 0, "satisfied": 0})
        bk_d["total"] += 1
        if lat is not None:
            bk_d["completed"] += 1
            if lat <= deadline:
                bk_d["satisfied"] += 1
                satisfied += 1
    satisfaction_rate = satisfied / max(1, total)
    useful_goodput = satisfied / max(0.001, makespan_ms / 1000.0) if makespan_ms > 0 else 0.0
    return {
        "total": total,
        "completed": completed,
        "rejected": rejected,
        "deadline_satisfied": satisfied,
        "deadline_satisfaction_rate": round(satisfaction_rate, 6),
        "completion_rate": round(completed / max(1, total), 6),
        "rejection_rate": round(rejected / max(1, total), 6),
        "useful_goodput_per_sec": round(useful_goodput, 4),
        "by_bucket": {k: dict(v) for k, v in sorted(by_bucket.items())},
    }


def _aggregate_slowdown(per_request: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_bucket: Dict[str, List[float]] = defaultdict(list)
    all_sd: List[float] = []
    score_by_bucket: Dict[str, List[float]] = defaultdict(list)
    for row in per_request:
        sd = row.get("final_slowdown")
        bk = str(row.get("workload_class") or row.get("size_bucket") or "")
        if sd is not None and sd > 0:
            if bk:
                by_bucket[bk].append(float(sd))
            all_sd.append(float(sd))
        sc = row.get("dispatch_score")
        if sc is not None and bk:
            score_by_bucket[bk].append(float(sc))
    out: Dict[str, Any] = {}
    for bk in ("short", "medium", "long", "xlong"):
        vals = by_bucket.get(bk)
        if vals:
            s = sorted(vals)
            out[f"mean_slowdown_{bk}"] = round(_mean(vals), 6)
            out[f"p95_slowdown_{bk}"] = round(_pct(s, 95), 6)
    if all_sd:
        s = sorted(all_sd)
        out["global_mean_slowdown"] = round(_mean(all_sd), 6)
        out["global_p95_slowdown"] = round(_pct(s, 95), 6)
    for bk in ("short", "medium", "long", "xlong"):
        vals = score_by_bucket.get(bk)
        if vals:
            s = sorted(vals)
            out[f"score_mean_{bk}"] = round(_mean(vals), 6)
            out[f"score_p95_{bk}"] = round(_pct(s, 95), 6)
    return out


async def run_load_test(
    *,
    base_url: str,
    mode: str,
    naive: bool,
    seed: int,
    total_requests: int,
    workload_mode: str,
    tick_ms: float,
    timeout_s: float,
    out_path: Optional[str],
    submit_concurrency: int,
    reset_before: bool = True,
    burst_gap_ms: float = 40.0,
    strip_metrics_time_series: bool = True,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    enc = tiktoken.get_encoding("cl100k_base")
    ns, nm, nl, nx = split_workload_counts(total_requests, workload_mode)
    loads = build_workloads(enc, rng, ns, nm, nl, nx)
    base = base_url.rstrip("/")

    sem = asyncio.Semaphore(max(1, int(submit_concurrency)))

    async with httpx.AsyncClient(timeout=120.0) as client:
        hr = await client.get(f"{base}/health")
        if hr.status_code != 200:
            raise RuntimeError(
                f"调度服务不可用 {base}/health -> {hr.status_code}。请先启动: python scripts/run_local.py"
            )
        if reset_before:
            await post_reset(client, base)

        async def one_submit(
            idx: int, prompt: str, max_tok: int, wclass: str
        ) -> Tuple[str, str, float]:
            cid = f"{seed:08x}{idx:06d}"
            body = {
                "prompt": prompt,
                "max_tokens": max_tok,
                "temperature": 0.5,
                "stream": False,
                "task_type": "general",
                "naive": naive,
                "exp_workload_class": wclass,
                "client_request_id": cid,
            }
            async with sem:
                r = await client.post(f"{base}/submit", json=body)
            if r.status_code >= 400:
                print(
                    f"POST /submit failed {r.status_code}: {_http_error_detail(r)}\n"
                    "常见原因：predictor 未启动或 PREDICTOR_BASE_URL 不对（默认 http://127.0.0.1:8000）。",
                    file=sys.stderr,
                )
            r.raise_for_status()
            rid = r.json()["request_id"]
            t1 = time.time() * 1000.0
            return rid, wclass, t1

        if workload_mode == "bursty":
            n_waves = 4
            chunk = max(1, math.ceil(len(loads) / n_waves))
            results: List[Tuple[str, str, float]] = []
            global_idx = 0
            for w in range(n_waves):
                slice_ = loads[w * chunk : (w + 1) * chunk]
                if not slice_:
                    break
                tasks = [
                    one_submit(global_idx + i, p, m, c)
                    for i, (p, m, c) in enumerate(slice_)
                ]
                batch = await asyncio.gather(*tasks)
                results.extend(batch)
                global_idx += len(slice_)
                if w < n_waves - 1 and slice_:
                    await asyncio.sleep(burst_gap_ms / 1000.0)
        else:
            tasks = [
                one_submit(i, p, m, c) for i, (p, m, c) in enumerate(loads)
            ]
            results = await asyncio.gather(*tasks)

        by_rid: Dict[str, ReqMeta] = {}
        submit_times: List[float] = []
        for rid, wclass, ts in results:
            m = ReqMeta(
                request_id=rid,
                workload_class=wclass,
                submit_time_ms=ts,
            )
            by_rid[rid] = m
            submit_times.append(ts)

        t_submit_min = min(submit_times) if submit_times else 0.0
        t_submit_max = max(submit_times) if submit_times else 0.0

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            sts = await asyncio.gather(
                *[client.get(f"{base}/status/{rid}") for rid in by_rid]
            )
            done = True
            for st in sts:
                st.raise_for_status()
                j = st.json()
                if j.get("status") not in ("completed", "failed"):
                    done = False
                    break
            if done:
                break
            if mode == "scheduler":
                tr = await client.post(f"{base}/tick")
                tr.raise_for_status()
            await asyncio.sleep(tick_ms / 1000.0)

        er = await client.get(f"{base}/events", params={"limit": 100_000})
        er.raise_for_status()
        events = er.json().get("events") or []

        dispatch_m, completion_m, comp_det = parse_event_times(events)

        completion_ts_list: List[float] = []
        total_latencies: List[float] = []
        queue_delays: List[float] = []

        for rid, m in by_rid.items():
            m.dispatch_time_ms = dispatch_m.get(rid)
            m.completion_time_ms = completion_m.get(rid)
            sj = (await client.get(f"{base}/status/{rid}")).json()
            m.queue_type = str(sj.get("queue_type", ""))
            m.promoted = bool(sj.get("promoted", False))
            m.size_bucket = str((sj.get("profile") or {}).get("size_bucket", ""))
            det = comp_det.get(rid) or {}
            res = det.get("result") or {}
            if isinstance(res, dict) and "output_tokens" in res:
                m.output_tokens = int(res["output_tokens"])
            if m.dispatch_time_ms is not None:
                m.queue_delay_ms = m.dispatch_time_ms - m.submit_time_ms
            if m.completion_time_ms is not None:
                m.total_latency_ms = m.completion_time_ms - m.submit_time_ms
                completion_ts_list.append(m.completion_time_ms)
                total_latencies.append(m.total_latency_ms)
            if m.queue_delay_ms is not None:
                queue_delays.append(m.queue_delay_ms)

        t_complete_max = max(completion_ts_list) if completion_ts_list else t_submit_max
        makespan = max(0.0, t_complete_max - t_submit_min)

        lat_sorted = sorted(total_latencies)

        def filt_class(name: str) -> List[float]:
            return [
                m.total_latency_ms
                for m in by_rid.values()
                if m.workload_class == name and m.total_latency_ms is not None
            ]

        def class_qd(name: str) -> List[float]:
            return [
                m.queue_delay_ms
                for m in by_rid.values()
                if m.workload_class == name and m.queue_delay_ms is not None
            ]

        short_lat = filt_class("short")
        short_lat_sorted = sorted(short_lat)
        heavy_wl_lat, heavy_wl_qd = _group_lat_qd(
            by_rid,
            lambda m: m.workload_class in ("medium", "long", "xlong"),
        )
        heavy_wl_sorted = sorted(heavy_wl_lat)
        heavy_bucket_lat, heavy_bucket_qd = _group_lat_qd(
            by_rid, lambda m: m.size_bucket in ("long", "xlong")
        )

        ev_counts = count_event_types(events)

        dispatch_breakdown: Dict[str, Dict[str, Any]] = {}
        dispatch_full: Dict[str, Dict[str, Any]] = {}
        for e in events:
            if e.get("type") != "dispatched":
                continue
            rid = str(e["request_id"])
            if rid in dispatch_full:
                continue
            det = e.get("detail") or {}
            dispatch_full[rid] = det
            qb = det.get("queue_delay_breakdown_by_bucket")
            if qb:
                dispatch_breakdown[rid] = qb

        per_request: List[Dict[str, Any]] = []
        for m in by_rid.values():
            det = dispatch_full.get(m.request_id) or {}
            row: Dict[str, Any] = {
                "request_id": m.request_id,
                "workload_class": m.workload_class,
                "size_bucket": m.size_bucket,
                "submit_time_ms": m.submit_time_ms,
                "dispatch_time_ms": m.dispatch_time_ms,
                "completion_time_ms": m.completion_time_ms,
                "queue_type": m.queue_type,
                "promoted": m.promoted,
                "output_tokens": m.output_tokens,
                "queue_delay_ms": m.queue_delay_ms,
                "total_latency_ms": m.total_latency_ms,
                "queue_delay_breakdown_by_bucket": dispatch_breakdown.get(
                    m.request_id
                ),
                "dispatch_meta": {
                    "path_type": det.get("path_type"),
                    "dispatch_trigger_source": det.get("dispatch_trigger_source"),
                    "entered_queue": det.get("entered_queue"),
                    "used_worker_queue": det.get("used_worker_queue"),
                    "waited_for_tick_ms": det.get("waited_for_tick_ms"),
                },
            }
            for k in GT_KEYS:
                if k in det:
                    row[k] = det[k]
            pc = det.get("predicted_cost") or 0
            if pc > 0 and m.total_latency_ms is not None and m.total_latency_ms > 0:
                row["final_slowdown"] = round(m.total_latency_ms / float(pc), 6)
            cd = comp_det.get(m.request_id) or {}
            if "final_slowdown" in cd:
                row["final_slowdown_server"] = cd["final_slowdown"]
            if "response_time_ms" in cd:
                row["response_time_ms"] = cd["response_time_ms"]
            per_request.append(row)

        def _avg_breakdown_key(
            pred,
        ) -> Dict[str, float]:
            keys = (
                "waiting_for_release_ms",
                "waiting_for_budget_ms",
                "waiting_for_backoff_ms",
                "waiting_for_tick_ms",
            )
            acc = {k: [] for k in keys}
            for row in per_request:
                if not pred(row):
                    continue
                qb = row.get("queue_delay_breakdown_by_bucket")
                if not isinstance(qb, dict):
                    continue
                for k in keys:
                    if k in qb:
                        acc[k].append(float(qb[k]))
            return {k: round(_mean(v), 4) for k, v in acc.items() if v}

        qd_agg = {
            "short": _avg_breakdown_key(lambda row: row["workload_class"] == "short"),
            "heavy_mlx": _avg_breakdown_key(
                lambda row: row["workload_class"] in ("medium", "long", "xlong")
            ),
        }

        server_metrics: Dict[str, Any] = {}
        mr = await client.get(f"{base}/metrics")
        if mr.status_code == 200:
            server_metrics = mr.json()
            if strip_metrics_time_series:
                sm_out = dict(server_metrics)
                sm_out.pop("interactive_budget_usage_over_time", None)
                sm_out.pop("heavy_budget_usage_over_time", None)
                server_metrics = sm_out

        report: Dict[str, Any] = {
            "mode": mode,
            "naive_flag": naive,
            "seed": seed,
            "workload_mode": workload_mode,
            "total_requests": len(by_rid),
            "tick_ms": tick_ms,
            "global": {
                "total_requests": len(by_rid),
                "average_latency_ms": round(_mean(total_latencies), 4),
                "p50_latency_ms": round(_pct(lat_sorted, 50), 4),
                "p95_latency_ms": round(_pct(lat_sorted, 95), 4),
                "p99_latency_ms": round(_pct(lat_sorted, 99), 4),
                "makespan_ms": round(makespan, 4),
                "average_queue_delay_ms": round(_mean(queue_delays), 4),
                "submit_burst_span_ms": round(t_submit_max - t_submit_min, 4),
            },
            "group_short_workload": {
                "count": len(short_lat),
                "avg_latency_ms": round(_mean(short_lat), 4),
                "p50_latency_ms": round(_pct(short_lat_sorted, 50), 4),
                "p95_latency_ms": round(_pct(short_lat_sorted, 95), 4),
                "avg_queue_delay_ms": round(_mean(class_qd("short")), 4),
            },
            "group_heavy_workload": {
                "count": len(heavy_wl_lat),
                "avg_latency_ms": round(_mean(heavy_wl_lat), 4),
                "p95_latency_ms": round(_pct(heavy_wl_sorted, 95), 4),
                "avg_queue_delay_ms": round(_mean(heavy_wl_qd), 4),
                "note": "medium + long + xlong（与 heavy 队列一致）",
            },
            "group_heavy_workload_long_xlong": {
                "count": len(heavy_wl_lat),
                "avg_latency_ms": round(_mean(heavy_wl_lat), 4),
                "p95_latency_ms": round(_pct(heavy_wl_sorted, 95), 4),
                "avg_queue_delay_ms": round(_mean(heavy_wl_qd), 4),
            },
            "group_heavy_bucket_long_xlong": {
                "count": len(heavy_bucket_lat),
                "avg_latency_ms": round(_mean(heavy_bucket_lat), 4),
                "avg_queue_delay_ms": round(_mean(heavy_bucket_qd), 4),
            },
            "group_by_workload_class": {
                "short": {
                    "avg_latency_ms": round(_mean(filt_class("short")), 4),
                    "avg_queue_delay_ms": round(_mean(class_qd("short")), 4),
                },
                "medium": {
                    "avg_latency_ms": round(_mean(filt_class("medium")), 4),
                    "avg_queue_delay_ms": round(_mean(class_qd("medium")), 4),
                },
                "long": {
                    "avg_latency_ms": round(_mean(filt_class("long")), 4),
                    "avg_queue_delay_ms": round(_mean(class_qd("long")), 4),
                },
                "xlong": {
                    "avg_latency_ms": round(_mean(filt_class("xlong")), 4),
                    "avg_queue_delay_ms": round(_mean(class_qd("xlong")), 4),
                },
            },
            "events_summary": {
                "enqueued_count": ev_counts.get("enqueued", 0),
                "delayed_count": ev_counts.get("delayed", 0),
                "promoted_count": ev_counts.get("promoted", 0),
                "dispatched_count": ev_counts.get("dispatched", 0),
                "completed_count": ev_counts.get("completed", 0),
                "rejected_count": ev_counts.get("rejected", 0),
                "failed_count": ev_counts.get("failed", 0),
            },
            "queue_delay_breakdown_aggregate": qd_agg,
            "ground_truth_aggregates": aggregate_ground_truth(per_request),
            "quota_path_metrics": aggregate_quota_path_metrics(
                per_request, server_metrics
            ),
            "slo_metrics": _aggregate_slo(per_request, makespan),
            "slowdown_metrics": _aggregate_slowdown(per_request),
            "server_metrics_final": server_metrics,
            "per_request": per_request,
        }

        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

        return report


def print_summary(r: Dict[str, Any]) -> None:
    g = r["global"]
    print("\n=== Load test summary ===")
    print(f"mode: {r['mode']} (naive={r['naive_flag']})  workload={r.get('workload_mode')}")
    print(f"total_requests: {g['total_requests']}")
    print(
        f"latency ms — avg={g['average_latency_ms']} p50={g['p50_latency_ms']} "
        f"p95={g['p95_latency_ms']} p99={g['p99_latency_ms']}"
    )
    print(f"makespan_ms: {g['makespan_ms']}  avg_queue_delay_ms: {g['average_queue_delay_ms']}")
    print("\n--- short (synthetic class) ---")
    print(r["group_short_workload"])
    print("\n--- heavy workload medium+long+xlong (synthetic) ---")
    print(r.get("group_heavy_workload") or r["group_heavy_workload_long_xlong"])
    print("\n--- heavy bucket long+xlong (profile) ---")
    print(r["group_heavy_bucket_long_xlong"])
    print("\n--- by workload class ---")
    print(r["group_by_workload_class"])
    print("\n--- events ---")
    print(r["events_summary"])


def main() -> None:
    p = argparse.ArgumentParser(description="Scheduler MVP load test")
    p.add_argument("--mode", choices=("naive", "scheduler"), required=True)
    p.add_argument(
        "--base-url",
        default=os.environ.get("SCHEDULER_BASE_URL", "http://127.0.0.1:8010"),
    )
    p.add_argument("--out", default="test_result.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-requests", type=int, default=120)
    p.add_argument(
        "--workload-mode",
        choices=("balanced", "short_heavy_mix", "heavy_dominated", "bursty", "sharegpt_real"),
        default="balanced",
    )
    p.add_argument("--tick-ms", type=float, default=50.0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument(
        "--submit-concurrency",
        type=int,
        default=8,
        help="同时 POST /submit 的最大并发（减轻 predictor 压力）",
    )
    p.add_argument(
        "--no-reset",
        action="store_true",
        help="跳过 POST /reset（仅调试；多次运行可能污染 events_summary）",
    )
    p.add_argument(
        "--burst-gap-ms",
        type=float,
        default=40.0,
        help="workload_mode=bursty 时波次间隔（毫秒）",
    )
    args = p.parse_args()

    naive = args.mode == "naive"
    r = asyncio.run(
        run_load_test(
            base_url=args.base_url,
            mode=args.mode,
            naive=naive,
            seed=args.seed,
            total_requests=args.total_requests,
            workload_mode=args.workload_mode,
            tick_ms=args.tick_ms,
            timeout_s=args.timeout,
            out_path=args.out,
            submit_concurrency=args.submit_concurrency,
            reset_before=not args.no_reset,
            burst_gap_ms=args.burst_gap_ms,
        )
    )
    print_summary(r)
    print(f"File: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
