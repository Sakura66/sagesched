# Black-box LLM API — Predictor v2（MVP 工程升级版）

面向黑盒 LLM API 的**输入侧**工作量与成本预测服务。在保留 **FastAPI + SQLite + FAISS + MiniLM + 回放模拟器** 的前提下，v2 强化了：**可证伪的离线评估（strict replay）**、**tenant/global 双池检索**、**分布与成本摘要**、**置信度与 fallback 分级**、**调度导向的 risk_score**，以及 **ingest/predict 的 fail-open**。

## 环境

- Python 3.11+
- 无需 GPU（`faiss-cpu`；嵌入默认 `all-MiniLM-L6-v2`）

## 快速开始

```bash
cd predictor
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 可选
python scripts/seed_mock_data.py
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

健康检查：`GET http://127.0.0.1:8000/health`

## API

### `POST /predict`

请求体在 v1 基础上可增加 **`tenant_id`**（可选，空则使用 `provider+model+task_type` 作为 pseudo-scope）。

默认同 v1 兼容字段：`size_bucket`、`expected_output_tokens_p50` / `p90`、`risk_score`、`debug_info`。

**v2 默认额外返回（供调度器使用）**：

- `confidence_score`（0~1，规则融合可解释）
- `fallback_level`：`tenant_neighbors` | `mixed_neighbors` | `global_neighbors` | `heuristic_prior`
- `predicted_cost_p50` / `predicted_cost_p90` / `predicted_cost_p95`（见下方成本公式）

**查询参数**：

- `include_distribution_summary=true`：额外返回  
  `output_tokens_distribution_summary`（sample_count、mean、std、p50–p99、histogram）与  
  `cost_distribution_summary`（mean_cost、p50–p99 cost）。

### 成本公式（与实现一致）

\[
\text{cost} = \text{input\_tokens} \times \text{output\_tokens} + \frac{\text{output\_tokens}^2}{2}
\]

### `risk_score`（v2 定义）

综合以下因素到 \([0,1]\)，更贴近「调度风险」而非仅输出长度：

- 输出分位数尾部（约 p90/p50 比值）
- 成本尾部（邻居样本的 p95_cost 相对 `workload_cost(prompt_tokens, max_tokens)` 的归一化）
- 置信度惩罚（confidence 越低略抬高 risk）
- `heuristic_prior` 的保守加成

### `POST /ingest`

可带 **`tenant_id`**。写入 SQLite；对 **归一化后的 prompt** 做 embedding 并写入 FAISS。

- 若 embedding/FAISS 失败：**仍写入历史行**，响应 `message=ok_but_not_indexed`，`faiss_indexed=false`（可后续 `rebuild_index.py` 修复索引）。

## 双池检索（单索引、逻辑分池）

1. **Tenant pool**：显式 `tenant_id` 命中同租户历史；否则 **pseudo-scope**：`provider + model + task_type`。
2. **Global pool**：其余近邻。
3. 逻辑：优先租户瀑布（与旧版相同的「成功 / 同模型」层级）；不足则用 **租户部分 + 全局 FAISS 序** 补齐；仍不足则 **heuristic_prior**。

物理上仍为 **单个 FAISS 索引**；未来可在此接口下换双索引实现。

## Prompt / 配置归一化（轻量）

- Prompt：`trim`、折叠空白、去掉典型 UUID / 时间戳样式片段（保守，避免误伤代码语义）。
- 嵌入使用归一化后的文本（与 ingest 一致）。**若从 v1 升级，建议重建 FAISS 索引**（`scripts/rebuild_index.py`）。

## 离线评估

### Strict replay（推荐，无自引用泄漏）

按 **时间序 / CSV 行序**：对每条样本先 **仅用此前已写入 replay 索引的历史** 做预测，再写入该样本。当前样本 **不会** 出现在自己的近邻中。

```bash
python scripts/run_evaluation.py --sqlite data/history.db --strict-replay \
  --json-out reports/eval_strict.json --markdown-out reports/eval_strict.md
python scripts/run_evaluation.py --csv path/to/export.csv --strict-replay
```

报告 `extras.strict_replay_detail` 中含：

- `strict_replay: true`
- `history_window_mode: all_prior_ordered`（当前为完整前缀；窗口上限可后续扩展）
- `use_tenant_pool` / `use_global_pool`（逻辑双池开启）
- `fallback_level_counts`、`heuristic_prior_rate`
- 覆盖率、邻居数分位数、token/cost 误差、Spearman、pairwise ordering、按历史规模与置信度分层等

### 全量索引模式（基线对比，存在自引用）

不加 `--strict-replay` 时仍为旧行为：加载磁盘全量 FAISS 评估，**指标偏乐观**，仅适合与 strict 对照。

### CSV 列

必填：`prompt`, `output_tokens`；可选：`tenant_id`, `max_tokens`, `temperature`, `provider`, `model`, `stream`, `task_type`, `total_latency_ms`, `success`, `timeout`。

## 回放模拟

```bash
python scripts/run_simulation.py --db data/history.db --concurrency 4
```

策略名（`--strategies` 逗号分隔）：

- `naive` / `fixed_concurrency` / `predicted_scheduler`（v1）
- **`predicted_scheduler_v2`**：在 v1 双队列上，使用 `token_cost_for_budget_v2`（低置信度 / `heuristic_prior` / `global_neighbors` 放大 inflight 占用），并对 risk 做保守上调以便进 heavy 队列。

## 测试

```bash
pytest tests/test_predictor_v2.py -q
```

## 配置（`settings.py` / 环境变量）

- `TOP_K_NEIGHBORS`, `MIN_NEIGHBORS_FOR_RETRIEVAL`
- `DISTRIBUTION_HISTOGRAM_BINS`
- `SIMULATOR_V2_LOW_CONFIDENCE`（模拟器 v2 保守阈值）
- `DATA_DIR`, `DB_PATH`, `FAISS_INDEX_PATH`, `FAISS_AUTOSAVE`, `EMBEDDING_MODEL_NAME`

## 目录结构（增量）

```
predictor/
  app/services/
    cost_model.py
    distribution.py
    normalization.py
    confidence.py
    retrieval_strategy.py
  app/eval/replay_buffer.py
  tests/test_predictor_v2.py
  ...
```

## 为什么更接近「产品化」

1. **Strict replay** 使离线指标与线上「历史只能来自过去」一致，避免自嗨式高分。  
2. **双池 + fallback_level + confidence** 支撑多租户冷启动与调度侧保守策略。  
3. **成本分位数** 与 **risk** 对齐调度语言（预算、尾延迟、准入）。  
4. **Fail-open** 保证预测链故障时仍有可解释默认值，主流程不裸崩。

## SageSched 优化（v3）

基于 [SageSched 论文](https://arxiv.org/abs/2603.07917) 实现的优化：

### 1. Gittins Index 调度策略

- **文件**: `app/scheduler/gittins.py`, `app/scheduler/gittins_scheduler.py`
- **原理**: 使用 Gittins Index 作为调度优先级（越低越优先），是最小化平均完成时间（TTLT）的理论最优策略
- **公式**: `G(D) = inf[Δ>0] E[min{X,Δ}] / P(X≤Δ)`

### 2. 相似度阈值过滤

- **配置**: `similarity_threshold` (默认 0.8)
- **说明**: 只保留高相似度邻居，提高预测质量
- **软回退**: 当严格过滤后邻居不足时，使用宽松阈值 (默认 0.6)

### 3. 分布感知调度

- **文件**: `app/services/distribution.py`
- **特性**:
  - 变异系数 (CV) 分析
  - 尾部比率分析
  - 自动策略建议 (aggressive/normal/conservative/cautious)
  - 基于分布特征的预算调整

### 4. 动态 Bucket 刷新

- **配置**: `gittins_num_buckets` (默认 10)
- **说明**: 将成本范围分成多个 bucket，只在跨越边界时更新 Gittins Index，减少计算开销

### 5. 历史窗口截断 (FIFO)

- **配置**: `history_window_size` (默认 10000)
- **说明**: 自动清理过期向量，保持索引规模可控

### 6. TTLT 评估指标

- **新指标**: `ttlt_mean`, `ttlt_p50`, `ttlt_p90`, `ttlt_p95`, `ttlt_p99`
- **调度效率**: `scheduling_efficiency`, `normalized_ttlt`

### 回放模拟新策略

```bash
python scripts/run_simulation.py --db data/history.db --concurrency 4 \
  --strategies naive,fixed_concurrency,predicted_scheduler_v2,gittins_scheduler
```

### 新增配置项 (`settings.py`)

```python
# 相似度阈值
similarity_threshold: float = 0.8
enable_strict_similarity_filtering: bool = True
relaxed_similarity_threshold: float = 0.6

# 历史窗口
history_window_size: int = 10000

# Gittins Index
gittins_num_buckets: int = 10
gittins_low_confidence_threshold: float = 0.35
gittins_heuristic_penalty: float = 1.5
```

## 已知风险与后续 TODO

- Strict replay 当前为 **CPU 逐条 embedding**，大数据集评估较慢；可缓存 prompt→vector、或批量预计算后按序模拟写入。
- ~~**历史窗口截断**（仅保留最近 N 条）未实现~~ ✅ 已实现 FIFO 滑动窗口
- 单索引双池在超大规模租户偏斜时可能需 **物理分索引** 或 IVF/HNSW。
- `risk_score` 权重为启发式，上线前应用 strict 报告在业务数据上校准。
- Gittins Index 在冷启动时使用默认值，需要足够的历史样本才能发挥效果。

## 后续扩展（与 v1 一致方向）

- LightGBM 融合检索特征与规则特征
- ONNX 嵌入、IVF/HNSW
- 与网关异步批量 ingest，降低 FAISS 写盘频率  
