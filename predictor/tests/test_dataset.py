#!/usr/bin/env python3
"""
测试数据集生成器 - 用于验证 token 预测功能。

测试集设计原则：
1. 覆盖不同 task_type: general, code, summarize, creative
2. 覆盖不同输出长度: short (≤64), medium (≤256), long (≤1024), xlong (>1024)
3. 覆盖边界情况: 极短/极长 prompt, 不同温度, 不同 max_tokens
4. 模拟真实场景: 多租户, 不同模型
"""

from __future__ import annotations

import csv
import json
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class TestSample:
    """测试样本"""
    prompt: str
    max_tokens: int
    temperature: float
    provider: str
    model: str
    stream: bool
    task_type: str
    tenant_id: Optional[str]
    expected_output_tokens: int  # 预期的实际输出 token 数
    expected_bucket: str  # 预期的 size_bucket
    description: str  # 测试用例描述


def generate_test_dataset() -> list[TestSample]:
    """生成全面的测试数据集"""
    samples: list[TestSample] = []

    # ========== 1. SHORT BUCKET 测试 (≤64 tokens) ==========

    # 1.1 简单问答 - 预期短回复
    samples.append(TestSample(
        prompt="Python 是什么？",
        max_tokens=256,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=35,
        expected_bucket="short",
        description="简单问答 - 预期短回复"
    ))

    samples.append(TestSample(
        prompt="1 + 1 等于几？",
        max_tokens=64,
        temperature=0.0,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=8,
        expected_bucket="short",
        description="极简数学问题"
    ))

    samples.append(TestSample(
        prompt="翻译成英文：你好",
        max_tokens=128,
        temperature=0.3,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=12,
        expected_bucket="short",
        description="简单翻译任务"
    ))

    # 1.2 摘要任务 - 压缩输出
    samples.append(TestSample(
        prompt="用一句话总结：机器学习是人工智能的一个分支，它使用算法让计算机从数据中学习。",
        max_tokens=128,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="summarize",
        tenant_id=None,
        expected_output_tokens=25,
        expected_bucket="short",
        description="一句话摘要"
    ))

    # ========== 2. MEDIUM BUCKET 测试 (65-256 tokens) ==========

    # 2.1 解释概念
    samples.append(TestSample(
        prompt="解释什么是 RESTful API，包括其主要特点。",
        max_tokens=512,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=180,
        expected_bucket="medium",
        description="概念解释 - 中等长度"
    ))

    # 2.2 代码片段
    samples.append(TestSample(
        prompt="写一个 Python 函数，实现二分查找。",
        max_tokens=512,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=150,
        expected_bucket="medium",
        description="简单代码生成"
    ))

    samples.append(TestSample(
        prompt="写一个 SQL 查询：找出订单金额最高的前 10 个客户。",
        max_tokens=256,
        temperature=0.3,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=85,
        expected_bucket="medium",
        description="SQL 查询生成"
    ))

    # 2.3 列表生成
    samples.append(TestSample(
        prompt="列出 5 个 Python 性能优化技巧，每个简要说明。",
        max_tokens=512,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=200,
        expected_bucket="medium",
        description="列表生成任务"
    ))

    # ========== 3. LONG BUCKET 测试 (257-1024 tokens) ==========

    # 3.1 详细解释
    samples.append(TestSample(
        prompt="详细解释 Transformer 架构，包括自注意力机制、位置编码、编码器和解码器的工作原理。",
        max_tokens=2048,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=650,
        expected_bucket="long",
        description="技术概念详解"
    ))

    # 3.2 代码实现
    samples.append(TestSample(
        prompt="用 Python 实现一个完整的 LRU Cache 类，包含 get 和 put 方法，附带详细注释。",
        max_tokens=1024,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=420,
        expected_bucket="long",
        description="完整代码实现"
    ))

    # 3.3 创意写作
    samples.append(TestSample(
        prompt="写一个关于 AI 觉醒的 500 字科幻故事。",
        max_tokens=1024,
        temperature=0.9,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="creative",
        tenant_id=None,
        expected_output_tokens=520,
        expected_bucket="long",
        description="创意写作 - 科幻故事"
    ))

    # 3.4 比较分析
    samples.append(TestSample(
        prompt="详细比较 PostgreSQL 和 MySQL 的优缺点，包括性能、功能、适用场景等方面。",
        max_tokens=2048,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=550,
        expected_bucket="long",
        description="技术比较分析"
    ))

    # ========== 4. XLONG BUCKET 测试 (>1024 tokens) ==========

    # 4.1 长代码生成
    samples.append(TestSample(
        prompt="用 Python 实现一个完整的 HTTP 服务器，支持 GET/POST 请求、静态文件服务、路由匹配、错误处理，并附带详细文档。",
        max_tokens=4096,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=1800,
        expected_bucket="xlong",
        description="复杂代码实现"
    ))

    # 4.2 长文章
    samples.append(TestSample(
        prompt="写一篇关于大语言模型发展历史、技术原理和未来趋势的技术博客，至少 2000 字。",
        max_tokens=8192,
        temperature=0.8,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="creative",
        tenant_id=None,
        expected_output_tokens=2500,
        expected_bucket="xlong",
        description="长篇技术文章"
    ))

    # 4.3 详细教程
    samples.append(TestSample(
        prompt="编写一份完整的 Docker 入门到精通教程，包括基础概念、常用命令、Dockerfile 编写、docker-compose 使用、最佳实践等。",
        max_tokens=8192,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=3200,
        expected_bucket="xlong",
        description="完整技术教程"
    ))

    # ========== 5. 边界情况测试 ==========

    # 5.1 极短 prompt
    samples.append(TestSample(
        prompt="Hi",
        max_tokens=256,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=15,
        expected_bucket="short",
        description="极短 prompt"
    ))

    # 5.2 低温度 - 更确定性输出
    samples.append(TestSample(
        prompt="解释什么是机器学习。",
        max_tokens=512,
        temperature=0.0,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=120,
        expected_bucket="medium",
        description="低温度输出"
    ))

    # 5.3 高温度 - 更随机
    samples.append(TestSample(
        prompt="用创意的方式解释量子计算。",
        max_tokens=1024,
        temperature=1.0,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="creative",
        tenant_id=None,
        expected_output_tokens=280,
        expected_bucket="long",
        description="高温度创意输出"
    ))

    # 5.4 max_tokens 限制
    samples.append(TestSample(
        prompt="详细解释深度学习的所有概念。",
        max_tokens=128,  # 很小的 max_tokens
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=110,  # 被 max_tokens 截断
        expected_bucket="medium",
        description="max_tokens 限制场景"
    ))

    # ========== 6. 多租户测试 ==========

    samples.append(TestSample(
        prompt="分析我们公司的销售数据趋势。",
        max_tokens=512,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id="tenant-alpha",
        expected_output_tokens=180,
        expected_bucket="medium",
        description="多租户场景 - tenant alpha"
    ))

    samples.append(TestSample(
        prompt="帮我优化这段代码的性能。",
        max_tokens=1024,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id="tenant-beta",
        expected_output_tokens=350,
        expected_bucket="long",
        description="多租户场景 - tenant beta"
    ))

    # ========== 7. 不同模型测试 ==========

    samples.append(TestSample(
        prompt="解释神经网络的基本原理。",
        max_tokens=512,
        temperature=0.7,
        provider="openai",
        model="gpt-4o",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=200,
        expected_bucket="medium",
        description="不同模型 - gpt-4o"
    ))

    samples.append(TestSample(
        prompt="写一个快速排序算法。",
        max_tokens=512,
        temperature=0.5,
        provider="anthropic",
        model="claude-3-sonnet",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=180,
        expected_bucket="medium",
        description="不同 provider - anthropic"
    ))

    # ========== 8. 特殊任务类型测试 ==========

    # 8.1 代码调试
    samples.append(TestSample(
        prompt="""修复这段代码的 bug:
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
# 问题：当 n 很大时非常慢""",
        max_tokens=1024,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=320,
        expected_bucket="long",
        description="代码调试任务"
    ))

    # 8.2 文档总结
    samples.append(TestSample(
        prompt="""总结以下技术文档的要点：

Kubernetes 是一个开源的容器编排平台，用于自动化部署、扩展和管理容器化应用程序。
它最初由 Google 设计，现在由 Cloud Native Computing Foundation 维护。
主要特性包括：服务发现和负载均衡、存储编排、自动部署和回滚、自愈功能、密钥和配置管理。""",
        max_tokens=512,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="summarize",
        tenant_id=None,
        expected_output_tokens=150,
        expected_bucket="medium",
        description="技术文档摘要"
    ))

    # 8.3 JSON 格式输出
    samples.append(TestSample(
        prompt="生成一个包含 5 个用户信息的 JSON 数组，每个用户包含 id, name, email, role 字段。",
        max_tokens=512,
        temperature=0.3,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id=None,
        expected_output_tokens=180,
        expected_bucket="medium",
        description="结构化 JSON 输出"
    ))

    # ========== 9. 相似 prompt 测试组 ==========
    # 用于验证相似查询的预测一致性

    samples.append(TestSample(
        prompt="解释什么是 Python。",
        max_tokens=256,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=85,
        expected_bucket="medium",
        description="相似 prompt 组 A-1"
    ))

    samples.append(TestSample(
        prompt="请解释一下 Python 是什么？",
        max_tokens=256,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=90,
        expected_bucket="medium",
        description="相似 prompt 组 A-2"
    ))

    samples.append(TestSample(
        prompt="Python 编程语言是什么？请介绍一下。",
        max_tokens=256,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=95,
        expected_bucket="medium",
        description="相似 prompt 组 A-3"
    ))

    # ========== 10. 冷启动/稀疏场景测试 ==========

    samples.append(TestSample(
        prompt="用 Haskell 实现一个 monad transformer stack。",
        max_tokens=1024,
        temperature=0.5,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="code",
        tenant_id="rare-tenant-001",
        expected_output_tokens=400,
        expected_bucket="long",
        description="冷启动 - 稀有语言任务"
    ))

    samples.append(TestSample(
        prompt="用芬兰语解释量子纠缠。",
        max_tokens=512,
        temperature=0.7,
        provider="openai",
        model="gpt-4.1-mini",
        stream=True,
        task_type="general",
        tenant_id=None,
        expected_output_tokens=200,
        expected_bucket="medium",
        description="冷启动 - 稀有语言输出"
    ))

    return samples


def export_to_csv(samples: list[TestSample], output_path: Path) -> None:
    """导出测试集为 CSV 格式"""
    fieldnames = [
        "prompt", "max_tokens", "temperature", "provider", "model",
        "stream", "task_type", "tenant_id", "output_tokens", "description"
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            row = {
                "prompt": sample.prompt,
                "max_tokens": sample.max_tokens,
                "temperature": sample.temperature,
                "provider": sample.provider,
                "model": sample.model,
                "stream": sample.stream,
                "task_type": sample.task_type,
                "tenant_id": sample.tenant_id or "",
                "output_tokens": sample.expected_output_tokens,
                "description": sample.description,
            }
            writer.writerow(row)
    print(f"Exported {len(samples)} samples to {output_path}")


def export_to_json(samples: list[TestSample], output_path: Path) -> None:
    """导出测试集为 JSON 格式"""
    data = []
    for sample in samples:
        item = asdict(sample)
        # 重命名字段以匹配 IngestRequest
        item["output_tokens"] = item.pop("expected_output_tokens")
        item["success"] = True
        item["timeout"] = False
        item["ttft_ms"] = 200 + random.randint(0, 300)
        item["total_latency_ms"] = 500 + item["output_tokens"] * 5 + random.randint(0, 500)
        data.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Exported {len(samples)} samples to {output_path}")


def print_dataset_summary(samples: list[TestSample]) -> None:
    """打印测试集统计摘要"""
    print("\n" + "=" * 60)
    print("测试数据集统计摘要")
    print("=" * 60)

    print(f"\n总样本数: {len(samples)}")

    # 按 bucket 统计
    buckets = {}
    for s in samples:
        buckets[s.expected_bucket] = buckets.get(s.expected_bucket, 0) + 1
    print("\n按 size_bucket 分布:")
    for bucket in ["short", "medium", "long", "xlong"]:
        count = buckets.get(bucket, 0)
        print(f"  {bucket:8s}: {count:3d} ({count/len(samples)*100:.1f}%)")

    # 按 task_type 统计
    tasks = {}
    for s in samples:
        tasks[s.task_type] = tasks.get(s.task_type, 0) + 1
    print("\n按 task_type 分布:")
    for task, count in sorted(tasks.items()):
        print(f"  {task:12s}: {count:3d} ({count/len(samples)*100:.1f}%)")

    # 按 tenant 统计
    tenants = sum(1 for s in samples if s.tenant_id)
    print(f"\n多租户样本: {tenants} ({tenants/len(samples)*100:.1f}%)")

    # 输出 token 范围
    tokens = [s.expected_output_tokens for s in samples]
    print(f"\n输出 token 范围: {min(tokens)} - {max(tokens)}")
    print(f"输出 token 平均: {sum(tokens)/len(tokens):.1f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    samples = generate_test_dataset()
    print_dataset_summary(samples)

    # 导出为 CSV 和 JSON
    test_data_dir = ROOT / "tests" / "data"
    test_data_dir.mkdir(parents=True, exist_ok=True)

    export_to_csv(samples, test_data_dir / "test_dataset.csv")
    export_to_json(samples, test_data_dir / "test_dataset.json")
