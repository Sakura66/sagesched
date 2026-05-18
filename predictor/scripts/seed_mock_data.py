#!/usr/bin/env python3
"""写入 mock 历史样本，便于本地验证 /predict。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("seed_mock")

from settings import settings
from app.services.embedding_service import EmbeddingService
from app.services.faiss_store import FaissVectorStore
from app.services.token_counter import count_prompt_tokens
from app.storage.database import HistoryDatabase, prompt_hash


def _samples():
    """(prompt, max_tokens, output_tokens, task_type, timeout) 等待扩展字段在循环里补全。"""
    base = [
        ("用一句话介绍 Python。", 256, 28, "general", False),
        ("把下面句子翻译成英文：你好世界。", 128, 12, "general", False),
        ("列出 3 个 REST API 设计最佳实践。", 512, 95, "general", False),
        ("解释什么是梯度下降，面向初学者。", 1024, 220, "general", False),
        ("写一个 bash 脚本：统计目录下 .py 文件数量。", 512, 140, "code", False),
        ("实现快速排序，语言任选，附简短说明。", 2048, 380, "code", False),
        ("把以下新闻压缩为 50 字以内摘要：……（略）人工智能正在……", 256, 48, "summarize", False),
        ("为电商网站写一段促销文案，语气活泼。", 512, 160, "creative", False),
        ("为什么 P99 延迟比平均值更能反映用户体验？", 1024, 180, "general", False),
        ("比较 Kafka 与 RabbitMQ 的适用场景。", 1024, 260, "general", False),
        ("SELECT * FROM users 有什么风险？如何改写？", 512, 130, "code", False),
        ("用表格对比 HTTP/1.1 与 HTTP/2。", 1024, 200, "general", False),
        ("写一封简短的请假邮件。", 256, 85, "general", False),
        ("什么是向量数据库？举两个使用场景。", 512, 150, "general", False),
        ("给 5 岁小孩解释云计算。", 512, 120, "general", False),
        ("输出一个 JSON：包含 name、age、skills 字段示例。", 256, 45, "code", False),
        ("详细推导贝叶斯公式并举例。", 2048, 520, "general", False),
        ("把这段文字改成更正式的商务语气：咱们这边先对齐一下。", 256, 55, "general", False),
        ("设计一个 LRU Cache API（get/put），说明复杂度。", 1024, 310, "code", False),
        ("列举常见 LLM 推理优化手段，简要说明。", 1024, 240, "general", False),
        ("写一段 regex 匹配邮箱，并解释各部分。", 512, 170, "code", False),
        ("用 bullet points 总结这篇文章要点（虚拟文章）。", 512, 130, "summarize", False),
        ("讲一个 200 字科幻微小说。", 512, 210, "creative", False),
        ("什么是 tail latency？如何测量？", 512, 145, "general", False),
        ("解释 CAP 定理，说明为什么不能三者兼得。", 1024, 280, "general", False),
        ("写一个 Dockerfile：运行 Python 3.11 的 FastAPI。", 1024, 220, "code", False),
        ("把用户问题改写为更适合检索的 query：怎么变慢了？", 256, 40, "general", False),
        ("输出 10 个中文数据增强句式模板。", 512, 190, "general", False),
        ("解释 FAISS 的 IVF 与 HNSW 大致差异。", 1024, 300, "general", False),
        ("给初级工程师的 Code Review 清单。", 1024, 250, "general", False),
        ("用伪代码描述二分查找。", 512, 95, "code", False),
        ("把下面这段话翻译为日语：谢谢你的帮助。", 128, 18, "general", False),
        ("分析这段日志可能的根因：Connection reset by peer。", 512, 160, "general", False),
        ("写一个 pytest 测试示例：测试加法函数。", 512, 125, "code", False),
        ("什么是 KV cache？在 LLM 推理里为何重要？", 1024, 290, "general", False),
        ("给产品经理解释什么是 token 计费。", 512, 155, "general", False),
        ("写 SQL：查找近 7 日活跃用户数。", 512, 85, "code", False),
        ("用类比解释反向传播。", 1024, 230, "general", False),
        ("把用户需求拆成验收标准：用户想导出报表。", 512, 140, "general", False),
        ("列举 5 个常见的 API 限流算法。", 512, 165, "general", False),
        ("写一段 k8s Deployment yaml 骨架。", 1024, 260, "code", False),
        ("总结：本对话讨论了哪些主题？", 256, 35, "summarize", False),
        ("写一首关于程序员的四行诗。", 256, 55, "creative", False),
        ("解释 z-score 标准化公式与用途。", 512, 130, "general", False),
        ("什么是 embedding？它和 one-hot 的区别？", 512, 175, "general", False),
        ("用三句话说明什么是 FastAPI。", 128, 42, "general", False),
        # 几条偏高输出 / 超时模拟
        ("请完整实现一个最小 Redis 协议解析器，含多种命令与错误处理。", 4096, 2800, "code", False),
        ("写一篇 3000 字以上的行业白皮书大纲并展开每一节。", 8192, 4100, "creative", False),
        ("详细比较十种排序算法，含稳定性、最好/最坏/平均复杂度、是否原地。", 4096, 1900, "general", False),
        ("模拟高负载下重复请求，记录延迟（虚构场景说明）。", 512, 400, "general", True),
    ]
    return base


def main() -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = HistoryDatabase(settings.db_path)
    store = FaissVectorStore(settings.embedding_dim, settings.faiss_index_path)
    store.load_or_empty()
    embedder = EmbeddingService(settings.embedding_model_name)

    provider = "openai"
    model = "gpt-4.1-mini"
    temperature = 0.7
    stream = True

    added = 0
    for prompt, max_tok, out_tok, task_type, timeout in _samples():
        pt, _ = count_prompt_tokens(prompt, model)
        ph = prompt_hash(prompt)
        row_id = db.insert_history(
            prompt=prompt,
            prompt_hash=ph,
            prompt_tokens=pt,
            max_tokens=max_tok,
            temperature=temperature,
            provider=provider,
            model=model,
            stream=stream,
            task_type=task_type,
            output_tokens=out_tok,
            ttft_ms=400 + (out_tok % 17) * 30,
            total_latency_ms=800 + out_tok * 8 + (500 if timeout else 0),
            success=not timeout,
            timeout=timeout,
        )
        vec = embedder.embed(prompt)
        store.add(row_id, vec)
        added += 1

    store.save()
    db.close()
    logger.info("Seeded %s rows. FAISS ntotal=%s", added, store.ntotal)


if __name__ == "__main__":
    main()
