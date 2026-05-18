"""
从历史表回放请求流，用真实 total_latency_ms 作为服务时间，比较三种派发策略的队列与尾延迟指标。
不调用外部 LLM API。
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from app.eval.evaluator import row_to_predict_request, true_bucket_from_output_tokens
from app.scheduler.gittins import DEFAULT_GITTINS_CONFIG, GittinsConfig
from app.scheduler.gittins_scheduler import (
    GittinsRequestProfile,
    GittinsScheduler,
    profile_to_gittins_profile,
)
from app.scheduler.policies import (
    DEFAULT_POLICY,
    SchedulerPolicy,
    is_heavy_profile,
    micro_delay_ms_for_heavy,
    token_cost_for_budget,
)
from app.scheduler.scheduler import RequestProfile, TwoQueueScheduler
from app.services.predictor import WorkloadPredictor

logger = logging.getLogger(__name__)

StrategyName = Literal[
    "naive",
    "fixed_concurrency",
    "predicted_scheduler",
    "predicted_scheduler_v2",
    "gittins_scheduler",  # SageSched 新增
]


def _parse_created_at_ms(rows: List[dict[str, Any]], default_gap_ms: int = 120) -> List[int]:
    """将 created_at 转为相对毫秒时间轴；解析失败则用固定间隔。"""
    ts_list: List[float] = []
    for r in rows:
        s = r.get("created_at")
        t = None
        if isinstance(s, str) and s.strip():
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
                try:
                    t = datetime.strptime(s.strip(), fmt).timestamp()
                    break
                except ValueError:
                    continue
        ts_list.append(t if t is not None else float("nan"))

    if all(math.isnan(t) for t in ts_list):
        return [i * default_gap_ms for i in range(len(rows))]

    base = None
    for t in ts_list:
        if not math.isnan(t):
            base = t
            break
    if base is None:
        return [i * default_gap_ms for i in range(len(rows))]

    out = []
    last = 0.0
    for i, t in enumerate(ts_list):
        if math.isnan(t):
            rel_ms = last + default_gap_ms
        else:
            rel_ms = (t - base) * 1000.0
            last = rel_ms
        out.append(int(rel_ms))
    return out


def _service_ms(row: dict[str, Any]) -> int:
    lat = row.get("total_latency_ms")
    if lat is not None and int(lat) > 0:
        return int(lat)
    ot = int(row.get("output_tokens", 1))
    return max(200, min(120_000, ot * 12 + 400))


def _build_profile(
    row: dict[str, Any],
    pred: dict[str, Any],
    rid: str,
    *,
    use_v2: bool = False,
) -> RequestProfile:
    risk = float(pred["risk_score"])
    conf = float(pred.get("confidence_score", 1.0))
    fb = str(pred.get("fallback_level", "tenant_neighbors"))
    if use_v2:
        if fb == "heuristic_prior":
            risk = min(0.99, risk + 0.12)
        if conf < 0.35:
            risk = min(0.99, risk + 0.08)
    return RequestProfile(
        request_id=rid,
        prompt_tokens=int(row["prompt_tokens"]),
        max_tokens=int(row["max_tokens"]),
        size_bucket=pred["size_bucket"],
        expected_output_tokens_p50=pred["expected_output_tokens_p50"],
        expected_output_tokens_p90=pred["expected_output_tokens_p90"],
        risk_score=risk,
        prompt=str(row.get("prompt", ""))[:200],
        confidence_score=conf,
        fallback_level=fb,
        predicted_cost_p50=float(pred.get("predicted_cost_p50", 0.0)),
        predicted_cost_p90=float(pred.get("predicted_cost_p90", 0.0)),
        predicted_cost_p95=float(pred.get("predicted_cost_p95", 0.0)),
        use_predictor_v2_cost=use_v2,
    )


@dataclass
class SimJob:
    request_id: str
    arrival_ms: int
    service_ms: int
    output_tokens: int
    is_heavy_truth: bool
    profile: Optional[RequestProfile] = None
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None


@dataclass
class SimMetrics:
    average_latency: float = 0.0
    p95_latency: float = 0.0
    p99_latency: float = 0.0
    makespan_ms: float = 0.0
    average_queue_delay: float = 0.0
    throughput_rps: float = 0.0
    heavy_request_wait_time_mean: float = 0.0
    sample_count: int = 0
    strategy: str = ""

    # SageSched 新增 TTLT 相关指标
    ttlt_mean: float = 0.0  # Time-To-Last-Token 均值
    ttlt_p50: float = 0.0
    ttlt_p90: float = 0.0
    ttlt_p95: float = 0.0
    ttlt_p99: float = 0.0
    normalized_ttlt: float = 0.0  # 归一化 TTLT（相对于服务时间）
    scheduling_efficiency: float = 0.0  # 调度效率 = 总服务时间 / makespan

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "sample_count": self.sample_count,
            "average_latency": round(self.average_latency, 4),
            "p95_latency": round(self.p95_latency, 4),
            "p99_latency": round(self.p99_latency, 4),
            "makespan_ms": round(self.makespan_ms, 4),
            "average_queue_delay": round(self.average_queue_delay, 4),
            "throughput_rps": round(self.throughput_rps, 6),
            "heavy_request_wait_time_mean": round(self.heavy_request_wait_time_mean, 4),
            # SageSched 新增
            "ttlt_mean": round(self.ttlt_mean, 4),
            "ttlt_p50": round(self.ttlt_p50, 4),
            "ttlt_p90": round(self.ttlt_p90, 4),
            "ttlt_p95": round(self.ttlt_p95, 4),
            "ttlt_p99": round(self.ttlt_p99, 4),
            "normalized_ttlt": round(self.normalized_ttlt, 4),
            "scheduling_efficiency": round(self.scheduling_efficiency, 6),
        }


def _finalize_jobs(jobs: List[SimJob], strategy: str) -> SimMetrics:
    latencies = []
    delays = []
    heavy_waits = []
    service_times = []
    ttlt_values = []  # Time-To-Last-Token
    t_end = 0
    t_start = float('inf')

    for j in jobs:
        if j.start_ms is None or j.end_ms is None:
            continue
        lat = j.end_ms - j.arrival_ms
        qd = j.start_ms - j.arrival_ms
        latencies.append(lat)
        delays.append(qd)
        service_times.append(j.service_ms)
        t_end = max(t_end, j.end_ms)
        t_start = min(t_start, j.arrival_ms)
        if j.is_heavy_truth:
            heavy_waits.append(qd)

        # TTLT: 从请求到达到最后一个 token 生成的时间
        # 这里用 end_ms - arrival_ms 作为 TTLT 的近似
        ttlt_values.append(lat)

    if not latencies:
        return SimMetrics(sample_count=len(jobs), strategy=strategy)

    arr = np.array(latencies, dtype=float)
    ttlt_arr = np.array(ttlt_values, dtype=float)
    svc_arr = np.array(service_times, dtype=float)

    makespan = float(t_end - t_start) if t_end > t_start else 0.0
    total_service_time = float(np.sum(svc_arr))

    # 调度效率：理想情况下（无限并发）makespan = max(service_time)
    # 实际情况 makespan 更大，效率 = 总服务时间 / (makespan * 并发数的估计)
    # 这里简化为 总服务时间 / makespan（反映了利用率）
    scheduling_efficiency = total_service_time / max(makespan, 1.0)

    # 归一化 TTLT：TTLT / 服务时间，衡量排队开销
    normalized_ttlt = float(np.mean(ttlt_arr / np.maximum(svc_arr, 1.0)))

    m = SimMetrics(
        sample_count=len(jobs),
        strategy=strategy,
        average_latency=float(np.mean(arr)),
        p95_latency=float(np.percentile(arr, 95)),
        p99_latency=float(np.percentile(arr, 99)),
        makespan_ms=makespan,
        average_queue_delay=float(np.mean(delays)),
        throughput_rps=(len(latencies) / (t_end / 1000.0)) if t_end > 0 else 0.0,
        heavy_request_wait_time_mean=(
            float(np.mean(heavy_waits)) if heavy_waits else 0.0
        ),
        # TTLT 指标
        ttlt_mean=float(np.mean(ttlt_arr)),
        ttlt_p50=float(np.percentile(ttlt_arr, 50)),
        ttlt_p90=float(np.percentile(ttlt_arr, 90)),
        ttlt_p95=float(np.percentile(ttlt_arr, 95)),
        ttlt_p99=float(np.percentile(ttlt_arr, 99)),
        normalized_ttlt=normalized_ttlt,
        scheduling_efficiency=scheduling_efficiency,
    )
    return m


def simulate_naive_infinite(jobs: List[SimJob]) -> SimMetrics:
    """无限并发：到达即开始，排队延迟为 0，完成时间 = 到达 + 服务时间。"""
    for j in jobs:
        j.start_ms = j.arrival_ms
        j.end_ms = j.arrival_ms + j.service_ms
    return _finalize_jobs(jobs, "naive")


def simulate_fixed_concurrency(jobs: List[SimJob], k: int) -> SimMetrics:
    """K 台并行 worker，FCFS，每条服务时间 = 历史 total_latency_ms。"""
    k = max(1, int(k))
    free_heap = [(0, i) for i in range(k)]
    heapq.heapify(free_heap)
    for j in sorted(jobs, key=lambda x: x.arrival_ms):
        free_t, wid = heapq.heappop(free_heap)
        start = max(j.arrival_ms, free_t)
        end = start + j.service_ms
        j.start_ms = start
        j.end_ms = end
        heapq.heappush(free_heap, (end, wid))
    return _finalize_jobs(jobs, f"fixed_concurrency(k={k})")


def simulate_predicted_scheduler(
    jobs: List[SimJob],
    *,
    k: int,
    policy: SchedulerPolicy,
    predictor: WorkloadPredictor,
    use_v2_profile: bool = False,
) -> SimMetrics:
    """
    事件驱动：完成事件先于同毫秒到达处理，释放槽位与 inflight token。
    TwoQueueScheduler 负责顺序、heavy 微延迟与饥饿提升。
    """
    k = max(1, int(k))
    # 从 job 的实际输出计算 model P90（用于自适应 budget）
    all_outs = [j.output_tokens for j in jobs if j.output_tokens > 0]
    model_p90 = float(np.percentile(all_outs, 90)) if all_outs else 0.0
    sched = TwoQueueScheduler(policy=policy, concurrency=k, model_p90=model_p90)
    by_id: Dict[str, SimJob] = {j.request_id: j for j in jobs}

    for j in jobs:
        row = getattr(j, "_row", None)
        if row is None:
            j.profile = RequestProfile(
                request_id=j.request_id,
                prompt_tokens=1,
                max_tokens=512,
                size_bucket="medium",
                expected_output_tokens_p50=128,
                expected_output_tokens_p90=256,
                risk_score=0.3,
            )
        else:
            pred = predictor.predict(row_to_predict_request(row))
            j.profile = _build_profile(row, pred, j.request_id, use_v2=use_v2_profile)

    for j in jobs:
        j.start_ms = None
        j.end_ms = None

    # (time_ms, tie, kind, rid) — tie 小优先：complete / wake 先于 arrival
    events: List[Tuple[int, int, str, str]] = []
    for j in jobs:
        heapq.heappush(events, (j.arrival_ms, 1, "arrival", j.request_id))

    active: Dict[str, Tuple[int, int]] = {}

    def running_tokens() -> int:
        return sum(c for _, c in active.values())

    budget_cap = sched._token_budget

    def try_dispatch(now_ms: int) -> None:
        while len(active) < k:
            free = k - len(active)
            sched.set_resources(free, running_tokens())
            sched.tick(now_ms)
            batch = sched.get_dispatchable_requests()
            if not batch:
                break
            for prof in batch:
                if len(active) >= k:
                    break
                job = by_id[prof.request_id]
                if job.start_ms is not None:
                    continue
                cost = token_cost_for_budget(
                    prof.expected_output_tokens_p90,
                    prof.expected_output_tokens_p50,
                    policy=policy,
                )
                if running_tokens() + cost > budget_cap:
                    sched.enqueue(prof, now_ms=now_ms)
                    break
                job.start_ms = now_ms
                job.end_ms = now_ms + job.service_ms
                active[job.request_id] = (job.end_ms, cost)
                heapq.heappush(events, (job.end_ms, 0, "complete", job.request_id))

    while events:
        t, _, kind, rid = heapq.heappop(events)
        if kind == "arrival":
            prof = by_id[rid].profile  # type: ignore[assignment]
            sched.enqueue(prof, now_ms=t)
            if is_heavy_profile(prof.size_bucket, prof.risk_score, policy=policy):
                wd = micro_delay_ms_for_heavy(prof.request_id, policy=policy)
                heapq.heappush(events, (t + wd, 0, "wake", "_"))
            try_dispatch(t)
        elif kind == "wake":
            try_dispatch(t)
        else:
            if rid in active:
                del active[rid]
            try_dispatch(t)

    label = "predicted_scheduler_v2" if use_v2_profile else "predicted_scheduler"
    return _finalize_jobs(jobs, f"{label}(k={k})")


def build_jobs_from_rows(rows: List[dict[str, Any]]) -> List[SimJob]:
    """由历史行构造 SimJob，并挂上 _row 供 predictor 使用。"""
    arrivals = _parse_created_at_ms(rows)
    jobs: List[SimJob] = []
    for i, row in enumerate(rows):
        rid = str(row.get("id", f"row-{i}"))
        svc = _service_ms(row)
        ot = int(row["output_tokens"])
        heavy = true_bucket_from_output_tokens(ot) in ("long", "xlong")
        j = SimJob(
            request_id=rid,
            arrival_ms=arrivals[i],
            service_ms=svc,
            output_tokens=ot,
            is_heavy_truth=heavy,
        )
        setattr(j, "_row", row)
        jobs.append(j)
    return jobs


def simulate_gittins_scheduler(
    jobs: List[SimJob],
    *,
    k: int,
    policy: SchedulerPolicy,
    predictor: WorkloadPredictor,
    gittins_config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
) -> SimMetrics:
    """
    SageSched Gittins Index 调度器模拟。

    使用 Gittins Index 优先级调度，而非双队列。
    """
    k = max(1, int(k))
    all_outs = [j.output_tokens for j in jobs if j.output_tokens > 0]
    model_p90 = float(np.percentile(all_outs, 90)) if all_outs else 0.0
    sched = GittinsScheduler(
        policy=policy, gittins_config=gittins_config,
        concurrency=k, model_p90=model_p90,
    )
    by_id: Dict[str, SimJob] = {j.request_id: j for j in jobs}

    # 为所有 job 生成 profile
    for j in jobs:
        row = getattr(j, "_row", None)
        if row is None:
            j.profile = RequestProfile(
                request_id=j.request_id,
                prompt_tokens=1,
                max_tokens=512,
                size_bucket="medium",
                expected_output_tokens_p50=128,
                expected_output_tokens_p90=256,
                risk_score=0.3,
            )
            # 同时创建 Gittins profile
            setattr(j, "_gittins_profile", GittinsRequestProfile(
                request_id=j.request_id,
                prompt_tokens=1,
                max_tokens=512,
                size_bucket="medium",
                expected_output_tokens_p50=128,
                expected_output_tokens_p90=256,
                risk_score=0.3,
            ))
        else:
            pred = predictor.predict(row_to_predict_request(row), include_distribution_summary=True)
            j.profile = _build_profile(row, pred, j.request_id, use_v2=True)
            # 创建 Gittins profile
            setattr(j, "_gittins_profile", profile_to_gittins_profile(
                j.request_id, pred, row
            ))

    for j in jobs:
        j.start_ms = None
        j.end_ms = None

    # 事件驱动模拟
    events: List[Tuple[int, int, str, str]] = []
    for j in jobs:
        heapq.heappush(events, (j.arrival_ms, 1, "arrival", j.request_id))

    active: Dict[str, Tuple[int, int]] = {}

    def running_tokens() -> int:
        return sum(c for _, c in active.values())

    def try_dispatch(now_ms: int) -> None:
        while len(active) < k:
            free = k - len(active)
            sched.set_resources(free, running_tokens())
            sched.tick(now_ms)
            batch = sched.get_dispatchable_requests()
            if not batch:
                break
            for prof in batch:
                if len(active) >= k:
                    break
                job = by_id[prof.request_id]
                if job.start_ms is not None:
                    continue
                cost = prof.effective_token_cost(policy)
                if running_tokens() + cost > sched._token_budget:
                    sched.enqueue(prof, now_ms=now_ms)
                    break
                job.start_ms = now_ms
                job.end_ms = now_ms + job.service_ms
                active[job.request_id] = (job.end_ms, cost)
                heapq.heappush(events, (job.end_ms, 0, "complete", job.request_id))

    while events:
        t, _, kind, rid = heapq.heappop(events)
        if kind == "arrival":
            gittins_prof = getattr(by_id[rid], "_gittins_profile", None)
            if gittins_prof:
                sched.enqueue(gittins_prof, now_ms=t)
            try_dispatch(t)
        elif kind == "complete":
            if rid in active:
                del active[rid]
            try_dispatch(t)

    return _finalize_jobs(jobs, f"gittins_scheduler(k={k})")


def run_strategy(
    jobs_template: List[SimJob],
    strategy: StrategyName,
    *,
    concurrency: int = 4,
    policy: SchedulerPolicy = DEFAULT_POLICY,
    predictor: Optional[WorkloadPredictor] = None,
    gittins_config: GittinsConfig = DEFAULT_GITTINS_CONFIG,
) -> SimMetrics:
    """拷贝 job 列表以免多次策略互相污染 start/end。"""
    jobs = [
        SimJob(
            request_id=j.request_id,
            arrival_ms=j.arrival_ms,
            service_ms=j.service_ms,
            output_tokens=j.output_tokens,
            is_heavy_truth=j.is_heavy_truth,
            profile=j.profile,
        )
        for j in jobs_template
    ]
    for a, b in zip(jobs, jobs_template):
        if getattr(b, "_row", None) is not None:
            setattr(a, "_row", getattr(b, "_row"))

    if strategy == "naive":
        return simulate_naive_infinite(jobs)
    if strategy == "fixed_concurrency":
        return simulate_fixed_concurrency(jobs, concurrency)
    if strategy == "predicted_scheduler":
        if predictor is None:
            raise ValueError("predicted_scheduler 需要 predictor")
        return simulate_predicted_scheduler(
            jobs, k=concurrency, policy=policy, predictor=predictor, use_v2_profile=False
        )
    if strategy == "predicted_scheduler_v2":
        if predictor is None:
            raise ValueError("predicted_scheduler_v2 需要 predictor")
        return simulate_predicted_scheduler(
            jobs, k=concurrency, policy=policy, predictor=predictor, use_v2_profile=True
        )
    if strategy == "gittins_scheduler":
        if predictor is None:
            raise ValueError("gittins_scheduler 需要 predictor")
        return simulate_gittins_scheduler(
            jobs, k=concurrency, policy=policy, predictor=predictor, gittins_config=gittins_config
        )
    raise ValueError(f"未知策略: {strategy}")
