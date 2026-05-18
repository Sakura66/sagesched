# 黑盒 LLM API 调度系统 — Scheduler MVP

请求 → **Predictor HTTP** → **双队列调度** → **拥塞敏感 Mock** → 释放 token 预算 → 事件记录。

## 依赖

- Python 3.11+
- 已运行的 **predictor** 服务（默认 `http://127.0.0.1:8000`）

## 安装与启动

```bash
cd scheduler_mvp
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 可选

# 终端 1：predictor（在 predictor/ 目录）
uvicorn app.main:app --port 8000

# 终端 2：调度服务
python scripts/run_local.py
```

默认调度端口 **8010**。跑 `load_test` / `run_congestion_test`（scheduler 模式）时，脚本每轮会请求大量 `GET /status`，Uvicorn 默认逐条打访问日志，看起来像「无限刷屏」。可改用：`SCHEDULER_ACCESS_LOG=0 python scripts/run_local.py`。

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/submit` | body 同 predictor `/predict`，另可选 `naive`、`exp_workload_class`、`client_request_id` |
| POST | `/reset` | 清空 repo / events / metrics / 队列 / budget 用量 / Mock 拥塞统计；取消在途 worker 任务 |
| POST | `/admin/config` | 热更新 **双预算**（`interactive_max_tokens` / `heavy_max_tokens` 或 legacy `max_inflight_tokens` 按 30/70 拆分）、`heavy_reject_backoff_ms`、饥饿、micro-delay、Mock 拥塞；可选 **`adaptive_scheduler_enabled`** + **`adaptive`**（拥塞感知三档模式） |
| GET | `/status/{id}` | 队列状态、profile、`exp_workload_class` |
| POST | `/tick` | 一轮调度 |
| GET | `/metrics` | 双队列长度、interactive/heavy **独立** reserved、blocked 计数、`retry_count_by_bucket`、budget 用量时间序列（有上限）；启用 adaptive 时含 **`adaptive`**（`mode_switch_count`、各 mode 停留时间、`avg_load`/`peak_load`） |
| GET | `/events` | 最近事件 |
| GET | `/health` | 存活 |

### `exp_workload_class`（实验负载）

取值 `short` / `medium` / `long` / `xlong` 时，在 predictor 返回后**覆盖**桶与 `p50/p90` 区间，使 Mock 基线延迟与调度预留与合成类别一致。

### `client_request_id`

可复现实验用固定 ID（4~128，仅 `a-zA-Z0-9_-`）。`load_test.py` / `sweep_test.py` 会自动生成。

## 目录与职责

```
scheduler_mvp/
  settings.py
  app/
    main.py
    scheduler/
      runtime_config.py     # 可调参数、队列划分、reserved_cost、实验桶边界
      engine.py
      congestion_controller.py  # 拥塞估计 + free/moderate/congested 模式参数
      budget.py
      queues.py
      models.py
      policies.py           # 仅历史说明，逻辑在 runtime_config
    dispatcher/
      congestion_state.py   # inflight 请求数 / token 负载
      provider_client.py    # 拥塞敏感 Mock
      worker.py
    storage/
    metrics/
  scripts/
    run_local.py
    load_test.py
    sweep_test.py
    run_qos_benchmark.py
    run_adaptive_benchmark.py
    run_structure_ablation.py
    run_hybrid_benchmark.py
```

## 核心规则摘要（short-first QoS，可由 `/admin/config` 覆盖）

- **双预算**：`interactive` 池仅服务 **short**；`heavy` 池仅服务 **medium / long / xlong**，互不挤占。  
- **队列**：interactive = **仅 short**；heavy = **medium + long + xlong**（固定，不再区分 mode_a/mode_b）。  
- **预留 cost**：**short** = `prompt + p50`；**非 short** = `prompt + 0.5*p50 + 0.5*p90`。  
- **tick 派发序**：① 先尽量派发 **interactive（short）**；② 再派发 **heavy**（promoted 优先，仍只用 heavy 池）。  
- **heavy budget reject**：可配 `heavy_reject_backoff_ms`（>0 时设置 `next_retry_at_ms`，减轻 reject 风暴）；short 仍每 tick 可试。  
- **饥饿**：仅 **heavy** 队列；`promoted` 只参与 heavy 派发。  
- **heavy micro-delay**：按桶 `micro_delay_*_ms`。  

**Mock**：`final_latency ≈ base_per_token_ms × p50 × congestion_factor + jitter`（拥塞敏感）。

## QoS 对照实验（`scripts/run_qos_benchmark.py`）

自动跑：**naive**、**双池 unlimited**、**双池 3k/7k**、**双池 + heavy backoff** × **balanced / heavy_dominated** × **medium / high** 拥塞（固定 seed）。

```bash
python scripts/run_qos_benchmark.py --seed 42 --total-requests 120 --tick-ms 10 --out qos_benchmark_results.json
```

结果 JSON 含每组 `summaries_flat` 与调度行为（`short_budget_blocked_count`、`heavy_budget_blocked_count`、`retry_count_by_bucket` 等）。`load_test` 报告另含 `queue_delay_breakdown_aggregate`。

## Adaptive 拥塞感知调度实验（`scripts/run_adaptive_benchmark.py`）

对比 **naive**、**current_static_scheduler**（静态 3k/7k dual budget）、**adaptive_scheduler**（按 `inflight/threshold` 与可选 mock `congestion_factor` 混合负载估计，在 free/moderate/congested 三档间切换）。固定 seed，输出 `adaptive_benchmark_results.json`。

```bash
python scripts/run_adaptive_benchmark.py --seed 42 --total-requests 60 --tick-ms 10 --out adaptive_benchmark_results.json
```

### 如何切换拥塞档位

脚本内建 **medium** / **high** 两组 `mock`（与 `run_qos_benchmark.py` 一致），通过跑不同 congestion 行对比即可。自定义时需 `POST /admin/config` 传 `mock`（如 `threshold_tokens`、`congestion_alpha`）。

### 如何看 mode 切换结果

- 控制台每组末尾打印 `adaptive_mode=…`、`switches=…`。  
- JSON：`summaries_flat[].adaptive_behavior`（`mode_switch_count`、`time_in_*_mode_ms`、`avg_load`、`peak_load`、`current_mode`）。  
- 运行时：`GET /metrics` → `adaptive` 对象（与引擎内 `CongestionController` 状态一致）。

### 如何判断 adaptive 是否有效

1. **medium 拥塞**：`adaptive` 的 **short P95**、**avg_queue_delay** 是否更接近 **naive**，且优于 **current_static_scheduler**（静态 tick 排队税）。  
2. **high 拥塞**：对比 **global / short P95**、**makespan**、**rejected_count**：adaptive 应不劣于静态，并尽量压低尾延迟。  
3. **行为**：`time_in_free_mode_ms` 高表示多数时间贴近 naive；`time_in_congested_mode_ms` 与 `rejected` 升高表示已进入强力控 heavy。  
4. 可调 `adaptive` 子对象：`free_max_load` / `congested_min_load`、`blend_congestion_factor`、各档 `interactive_max` / `heavy_max` / `heavy_reject_backoff_ms` / `micro_delay_*`。

### `/admin/config` 示例（启用 adaptive）

```json
{
  "adaptive_scheduler_enabled": true,
  "adaptive": {
    "free_max_load": 0.5,
    "congested_min_load": 1.0,
    "blend_congestion_factor": 0.25,
    "free": { "interactive_max": "unlimited", "heavy_max": "unlimited", "zero_reserved_cost": true },
    "moderate": { "interactive_max": 8000, "heavy_max": 16000 },
    "congested": { "interactive_max": 3000, "heavy_max": 7000, "heavy_reject_backoff_ms": 100 }
  }
}
```

### 结构级消融（`scripts/run_structure_ablation.py`）

对比 **direct_naive**（`naive=true` 立即派发）、**naive_with_framework**（经队列+tick+worker，无预算/delay）、**fastpath_only**（short 直派，非 short 走框架）、**current_adaptive**。`/reset` 会恢复默认 runtime/budget，避免上一轮配置泄漏。

```bash
python scripts/run_structure_ablation.py --seed 42 --total-requests 60 --tick-ms 10 --out structure_ablation_results.json
```

`structure_ablation_mode`：`naive_with_framework` | `fastpath_only` | 省略（与 `null` 同，由 reset 清空）。

### Hybrid 短请求直派 + 事件驱动（`scripts/run_hybrid_benchmark.py`）

- **`dispatch_mode`**：`short_direct_heavy_scheduled` | `short_direct_heavy_adaptive` | `scheduler_path_only` | `default`。短请求在负载低于 **`hybrid_short_load_max`**（相对 mock `threshold_tokens`）且未超 `max_inflight_tokens` 时 **直派**（不进入 DualQueues，不依赖 tick）。  
- **派发**：`submit` 结束、`worker` 预算释放后触发 `_dispatch_round`；`POST /tick` 仅作低频 housekeeping（实验建议 **`--tick-ms 100`**）。  
- **指标**：`GET /metrics` 含 `path_type_count`、`dispatch_trigger_count`、`dispatch_diagnostics`；`dispatched` 事件 detail 含 `path_type`、`dispatch_trigger_source`、`waited_for_tick_ms` 等。

```bash
python scripts/run_hybrid_benchmark.py --seed 42 --total-requests 60 --tick-ms 100 --out hybrid_benchmark_results.json
```

## 单次负载测试（`scripts/load_test.py`）

在 **scheduler**、**predictor** 已启动的前提下，于 `scheduler_mvp` 目录：

```bash
source .venv/bin/activate

# 默认：POST /reset → burst 提交 → 汇总（含 short P95、heavy 合成类 long+xlong）
python scripts/load_test.py --mode naive --out naive_result.json
python scripts/load_test.py --mode scheduler --tick-ms 10 --out scheduler_result.json
```

常用参数：

- `--total-requests`：总请求数（按 workload 比例拆分 short/medium/long/xlong）  
- `--workload-mode`：`balanced` | `short_heavy_mix` | `heavy_dominated` | `bursty`  
- `--tick-ms`：scheduler 模式下调度轮询间隔  
- `--seed`：随机打乱与 `client_request_id` 前缀  
- `--no-reset`：跳过 `/reset`（仅调试）  
- `--submit-concurrency`：提交并发上限  

对比 `naive_result.json` 与 `scheduler_result.json` 的 `global`、`group_short_workload`（含 **p95_latency_ms**）、`group_heavy_workload_long_xlong`。

## 参数扫描（`scripts/sweep_test.py`）

对多组 `tick_ms × workload × budget × queue_mode × cost × starvation × micro-delay` 自动：`/admin/config` → `/reset` → naive 与 scheduler 各跑 `--repeats` 次取平均，输出 `sweep_results.json` 与 `sweep_results.csv`，并给出 **推荐参数**（优先最大化 short P95 相对 naive 的改善，且约束 scheduler 的 makespan ≤ 1.35× naive、avg_latency ≤ 1.45× naive）。

```bash
# 小规模网格（约 64 组 × repeats × 2 模式）
python scripts/sweep_test.py --quick --repeats 2 --total-requests 80

# 全网格（规模很大，可用 --max-configs 截断）
python scripts/sweep_test.py --max-configs 20 --repeats 1 --total-requests 60
```

`--baseline-max-tokens` 需与 `.env` 中 `max_inflight_tokens` 一致，用于解析 `current` / `2x` / `5x`。

## 如何解读指标、判断 scheduler 是否更好

1. **short 体验**：看 `group_short_workload.p95_latency_ms` 与 `avg_queue_delay_ms`（scheduler 应通过控并发减轻 short 在拥塞下的尾延迟）。  
2. **整体**：`global.makespan_ms`、`average_latency_ms` 是否相对 naive 恶化过多（实验目标通常允许小幅换整体换 short 尾）。  
3. **heavy**：`group_heavy_workload_long_xlong` 是否可接受（调度可能让 heavy 多排队）。  
4. **行为**：`events_summary` 中 `rejected_count`（预算拒绝）、`promoted_count`（饥饿提升）、`delayed_count`（heavy micro-delay）。  
5. **可复现**：相同 `--seed` 与相同服务配置下 workload 构成与 request_id 确定；**墙钟时间**仍会带来微小差异，sweep 可用 `--repeats>1` 平滑。

## 快速验证 API

```bash
curl -s http://127.0.0.1:8010/submit -H "Content-Type: application/json" \
  -d '{"prompt":"用一句话介绍 Python","max_tokens":128,"task_type":"general","stream":false}'
curl -s -X POST http://127.0.0.1:8010/tick
curl -s http://127.0.0.1:8010/metrics
```

**502**：多为 predictor 不可达；确认 `PREDICTOR_BASE_URL` 与 predictor 进程。

## 推荐第一轮 sweep（起点）

在 `--quick` 网格下可优先关注：**tick_ms=5~10**、`budget_spec=2x` 或 `5x`、`queue_mode=mode_b`（仅 short 走 interactive）、`cost_mode=mix`、`starvation_ms=800`、`workload_mode=heavy_dominated` 或 `balanced`。最终以本机 `sweep_results.json` 的 `recommendation` 为准。
