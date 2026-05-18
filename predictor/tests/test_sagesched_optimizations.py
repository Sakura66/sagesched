"""
SageSched 优化测试。

验证以下优化：
1. Gittins Index 调度策略
2. 相似度阈值过滤
3. 分布感知调度
4. 动态 Bucket 刷新
5. 历史窗口截断
6. TTLT 评估指标
"""

import numpy as np
import pytest

from app.scheduler.gittins import (
    DEFAULT_GITTINS_CONFIG,
    GittinsConfig,
    GittinsIndexCache,
    compute_full_scheduling_metrics,
    compute_gittins_index_from_distribution,
    compute_gittins_index_from_samples,
    compute_scheduling_priority,
)
from app.scheduler.gittins_scheduler import (
    GittinsRequestProfile,
    GittinsScheduler,
)
from app.services.distribution import (
    DistributionMetrics,
    SchedulingDistributionSignals,
    compute_distribution_metrics,
    compute_full_distribution_analysis,
    compute_scheduling_signals_from_distribution,
)
from app.services.retrieval_strategy import (
    DEFAULT_RETRIEVAL_CONFIG,
    RetrievalConfig,
    filter_by_similarity_threshold,
)


class TestGittinsIndex:
    """Gittins Index 计算测试。"""

    def test_compute_gittins_from_samples_basic(self):
        """基本的 Gittins Index 计算。"""
        # 均匀分布的样本
        samples = [10.0, 20.0, 30.0, 40.0, 50.0]
        gittins = compute_gittins_index_from_samples(samples)

        # Gittins Index 应该是正数
        assert gittins > 0
        # 对于这种分布，Gittins 应该小于最大值
        assert gittins < max(samples)

    def test_compute_gittins_empty_samples(self):
        """空样本返回默认值。"""
        gittins = compute_gittins_index_from_samples([])
        assert gittins == DEFAULT_GITTINS_CONFIG.default_gittins_index

    def test_compute_gittins_few_samples(self):
        """样本过少返回默认值。"""
        gittins = compute_gittins_index_from_samples([10.0, 20.0])
        assert gittins == DEFAULT_GITTINS_CONFIG.default_gittins_index

    def test_gittins_lower_is_better(self):
        """低成本分布的 Gittins Index 应该更低。"""
        low_cost_samples = [5.0, 10.0, 15.0, 20.0, 25.0]
        high_cost_samples = [50.0, 100.0, 150.0, 200.0, 250.0]

        gittins_low = compute_gittins_index_from_samples(low_cost_samples)
        gittins_high = compute_gittins_index_from_samples(high_cost_samples)

        # 低成本应该有更低的 Gittins（更高优先级）
        assert gittins_low < gittins_high

    def test_gittins_from_distribution(self):
        """从分布统计量计算 Gittins Index。"""
        gittins = compute_gittins_index_from_distribution(
            mean=100.0,
            std=20.0,
            p50=95.0,
            p90=130.0,
            p95=150.0,
        )

        assert gittins > 0
        assert gittins < 200.0  # 应该在合理范围内


class TestGittinsIndexCache:
    """Gittins Index 缓存和动态刷新测试。"""

    def test_cache_initialization(self):
        """缓存初始化。"""
        cache = GittinsIndexCache()
        cache.initialize_buckets()

        assert len(cache.buckets) == DEFAULT_GITTINS_CONFIG.num_cost_buckets
        assert cache._initialized

    def test_cache_add_sample(self):
        """添加样本到缓存。"""
        cache = GittinsIndexCache()
        cache.initialize_buckets()

        bucket_to_refresh = cache.add_cost_sample(100.0)
        assert len(cache.cost_history) == 1

    def test_cache_bucket_refresh(self):
        """Bucket 刷新。"""
        cache = GittinsIndexCache()
        cache.initialize_buckets()

        # 添加足够多的样本触发刷新
        for i in range(15):
            cache.add_cost_sample(100.0 + i * 10)

        cache.refresh_all_buckets()

        # 检查统计信息
        stats = cache.get_bucket_stats()
        assert len(stats) > 0

    def test_cache_sliding_window(self):
        """滑动窗口限制历史大小。"""
        config = GittinsConfig()
        cache = GittinsIndexCache(config=config)
        cache.max_history_size = 100  # 小窗口便于测试
        cache.initialize_buckets()

        # 添加超过窗口大小的样本
        for i in range(150):
            cache.add_cost_sample(float(i * 10))

        # 历史应该被截断
        assert len(cache.cost_history) <= 100


class TestSchedulingPriority:
    """调度优先级计算测试。"""

    def test_priority_with_high_confidence(self):
        """高置信度不应该有惩罚。"""
        gittins, priority = compute_scheduling_priority(
            predicted_cost_p50=100.0,
            predicted_cost_p90=150.0,
            predicted_cost_p95=180.0,
            cost_std=30.0,
            confidence_score=0.8,
            fallback_level="tenant_neighbors",
        )

        # 高置信度，优先级应该接近基础 Gittins
        assert priority >= gittins * 0.9
        assert priority <= gittins * 1.2

    def test_priority_with_low_confidence(self):
        """低置信度应该有惩罚。"""
        gittins, priority = compute_scheduling_priority(
            predicted_cost_p50=100.0,
            predicted_cost_p90=150.0,
            predicted_cost_p95=180.0,
            cost_std=30.0,
            confidence_score=0.2,
            fallback_level="tenant_neighbors",
        )

        # 低置信度应该提高优先级值（降低优先级）
        assert priority > gittins

    def test_priority_with_heuristic_fallback(self):
        """启发式回退应该有惩罚。"""
        gittins, priority = compute_scheduling_priority(
            predicted_cost_p50=100.0,
            predicted_cost_p90=150.0,
            predicted_cost_p95=180.0,
            cost_std=30.0,
            confidence_score=0.8,
            fallback_level="heuristic_prior",
        )

        # 启发式回退应该提高优先级值
        assert priority > gittins


class TestSimilarityThreshold:
    """相似度阈值过滤测试。"""

    def test_filter_above_threshold(self):
        """高于阈值的邻居应该保留。"""
        paired = [
            ({"id": 1}, 0.9),
            ({"id": 2}, 0.85),
            ({"id": 3}, 0.75),
            ({"id": 4}, 0.65),
        ]

        filtered, used_relaxed = filter_by_similarity_threshold(
            paired,
            threshold=0.8,
            min_neighbors=2,
        )

        # 应该只保留 >= 0.8 的
        assert len(filtered) == 2
        assert not used_relaxed
        assert all(s >= 0.8 for _, s in filtered)

    def test_filter_soft_fallback(self):
        """软回退到宽松阈值。"""
        paired = [
            ({"id": 1}, 0.75),
            ({"id": 2}, 0.70),
            ({"id": 3}, 0.65),
            ({"id": 4}, 0.55),
        ]

        filtered, used_relaxed = filter_by_similarity_threshold(
            paired,
            threshold=0.8,
            min_neighbors=3,
        )

        # 应该回退到宽松阈值
        assert used_relaxed
        assert len(filtered) >= 3

    def test_filter_disabled(self):
        """禁用过滤时返回全部。"""
        config = RetrievalConfig(enable_strict_filtering=False)
        paired = [
            ({"id": 1}, 0.5),
            ({"id": 2}, 0.4),
        ]

        filtered, used_relaxed = filter_by_similarity_threshold(
            paired,
            threshold=0.8,
            min_neighbors=2,
            config=config,
        )

        assert len(filtered) == 2
        assert not used_relaxed


class TestDistributionMetrics:
    """分布指标计算测试。"""

    def test_compute_basic_metrics(self):
        """基本分布指标计算。"""
        samples = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        metrics = compute_distribution_metrics(samples)

        assert metrics.sample_count == 10
        assert metrics.mean == pytest.approx(55.0, rel=0.01)
        assert metrics.p50 == pytest.approx(55.0, rel=0.1)
        assert metrics.coefficient_of_variation > 0

    def test_distribution_width_narrow(self):
        """窄分布识别。"""
        # 低变异系数的样本
        samples = [98.0, 99.0, 100.0, 101.0, 102.0]
        metrics = compute_distribution_metrics(samples)

        assert metrics.distribution_width == "narrow"

    def test_distribution_width_wide(self):
        """宽分布识别。"""
        # 高变异系数的样本
        samples = [10.0, 50.0, 100.0, 500.0, 1000.0]
        metrics = compute_distribution_metrics(samples)

        assert metrics.distribution_width == "wide"


class TestSchedulingSignals:
    """调度信号计算测试。"""

    def test_signals_narrow_distribution(self):
        """窄分布应该允许激进调度。"""
        samples = [98.0, 99.0, 100.0, 101.0, 102.0]
        metrics = compute_distribution_metrics(samples)
        signals = compute_scheduling_signals_from_distribution(
            metrics,
            confidence_score=0.8,
            fallback_level="tenant_neighbors",
        )

        # 窄分布应该有较低的优先级调整
        assert signals.priority_adjustment <= 1.0
        assert signals.uncertainty_level == "low"
        assert signals.strategy_hint in ("normal", "aggressive")

    def test_signals_wide_distribution(self):
        """宽分布应该保守调度。"""
        samples = [10.0, 50.0, 100.0, 500.0, 1000.0]
        metrics = compute_distribution_metrics(samples)
        signals = compute_scheduling_signals_from_distribution(
            metrics,
            confidence_score=0.3,
            fallback_level="global_neighbors",
        )

        # 宽分布 + 低置信度应该保守
        assert signals.priority_adjustment > 1.0
        assert signals.budget_adjustment > 1.0
        assert signals.recommend_conservative

    def test_full_distribution_analysis(self):
        """完整分布分析。"""
        output_samples = [100.0, 150.0, 200.0, 250.0, 300.0]
        cost_samples = [1000.0, 2000.0, 3000.0, 4000.0, 5000.0]

        result = compute_full_distribution_analysis(
            output_samples,
            cost_samples,
            confidence_score=0.7,
            fallback_level="tenant_neighbors",
            max_tokens_cap=1024,
        )

        assert "output_tokens_distribution_summary" in result
        assert "cost_distribution_summary" in result
        assert "scheduling_signals" in result
        assert result["scheduling_signals"]["uncertainty_level"] in ("low", "medium", "high")


class TestGittinsScheduler:
    """Gittins 调度器测试。"""

    def test_scheduler_enqueue_and_dispatch(self):
        """基本的入队和派发。"""
        scheduler = GittinsScheduler()

        # 创建几个请求
        profiles = [
            GittinsRequestProfile(
                request_id=f"req-{i}",
                prompt_tokens=100,
                max_tokens=512,
                size_bucket="medium",
                expected_output_tokens_p50=100 * (i + 1),
                expected_output_tokens_p90=150 * (i + 1),
                risk_score=0.3,
                predicted_cost_p50=1000.0 * (i + 1),
                predicted_cost_p90=1500.0 * (i + 1),
                predicted_cost_p95=1800.0 * (i + 1),
                confidence_score=0.8,
            )
            for i in range(5)
        ]

        # 入队
        for p in profiles:
            scheduler.enqueue(p, now_ms=0)

        assert len(scheduler._queue) == 5

        # 设置资源并派发
        scheduler.set_resources(free_slots=2, inflight_tokens=0)
        scheduler.tick(100)
        dispatched = scheduler.get_dispatchable_requests()

        # 应该派发了一些请求
        assert len(dispatched) > 0
        assert len(dispatched) <= 2

    def test_scheduler_priority_ordering(self):
        """验证有效优先级的计算。"""
        scheduler = GittinsScheduler()

        # 低成本请求 - 高置信度，无惩罚
        low_cost = GittinsRequestProfile(
            request_id="low-cost",
            prompt_tokens=100,
            max_tokens=512,
            size_bucket="short",
            expected_output_tokens_p50=50,
            expected_output_tokens_p90=80,
            risk_score=0.2,
            predicted_cost_p50=500.0,
            predicted_cost_p90=800.0,
            predicted_cost_p95=1000.0,
            confidence_score=0.9,
            fallback_level="tenant_neighbors",
        )

        # 高成本请求 - 低置信度，有惩罚
        high_cost = GittinsRequestProfile(
            request_id="high-cost",
            prompt_tokens=1000,
            max_tokens=2048,
            size_bucket="long",
            expected_output_tokens_p50=500,
            expected_output_tokens_p90=800,
            risk_score=0.7,
            predicted_cost_p50=50000.0,
            predicted_cost_p90=80000.0,
            predicted_cost_p95=100000.0,
            confidence_score=0.2,  # 低置信度
            fallback_level="heuristic_prior",  # 启发式回退
        )

        # 入队
        scheduler.enqueue(low_cost, now_ms=0)
        scheduler.enqueue(high_cost, now_ms=0)

        # 验证低成本 + 高置信度的请求有效优先级更低（更优先）
        # 高成本 + 低置信度 + heuristic fallback 应该有更高的优先级值
        assert low_cost.effective_priority() < high_cost.effective_priority(), \
            f"Low cost priority {low_cost.effective_priority():.4f} should be < high cost {high_cost.effective_priority():.4f}"

        # 等待足够长时间
        scheduler.tick(200)

        # 设置资源
        scheduler.set_resources(free_slots=2, inflight_tokens=0)
        dispatched = scheduler.get_dispatchable_requests()

        # 应该派发两个请求
        assert len(dispatched) == 2

    def test_scheduler_starvation_prevention(self):
        """验证饥饿保护。"""
        from app.scheduler.policies import SchedulerPolicy

        policy = SchedulerPolicy(starve_after_ms=100)  # 短饥饿阈值
        scheduler = GittinsScheduler(policy=policy)

        # 添加高成本请求
        high_cost = GittinsRequestProfile(
            request_id="starving",
            prompt_tokens=1000,
            max_tokens=2048,
            size_bucket="long",
            expected_output_tokens_p50=500,
            expected_output_tokens_p90=800,
            risk_score=0.7,
            predicted_cost_p50=50000.0,
            predicted_cost_p90=80000.0,
            predicted_cost_p95=100000.0,
            confidence_score=0.9,
        )

        scheduler.enqueue(high_cost, now_ms=0)

        # 推进时间超过饥饿阈值
        scheduler.tick(200)

        # 应该触发了饥饿提升
        assert scheduler._starvation_promotions > 0

    def test_scheduler_stats(self):
        """调度器统计信息。"""
        scheduler = GittinsScheduler()

        profile = GittinsRequestProfile(
            request_id="test",
            prompt_tokens=100,
            max_tokens=512,
            size_bucket="medium",
            expected_output_tokens_p50=100,
            expected_output_tokens_p90=150,
            risk_score=0.3,
            predicted_cost_p50=1000.0,
            predicted_cost_p90=1500.0,
            predicted_cost_p95=1800.0,
            confidence_score=0.8,
        )

        scheduler.enqueue(profile, now_ms=0)

        stats = scheduler.get_stats()
        assert stats["total_enqueued"] == 1
        assert "gittins_cache_stats" in stats


class TestIntegration:
    """集成测试。"""

    def test_full_scheduling_metrics(self):
        """完整调度指标计算。"""
        result = compute_full_scheduling_metrics(
            cost_samples=[100.0, 200.0, 300.0, 400.0, 500.0],
            predicted_cost_p50=250.0,
            predicted_cost_p90=400.0,
            predicted_cost_p95=450.0,
            cost_mean=300.0,
            cost_std=141.4,
            confidence_score=0.7,
            fallback_level="tenant_neighbors",
        )

        assert result.gittins_index > 0
        assert result.adjusted_priority >= result.gittins_index
        assert not result.confidence_penalty_applied  # 0.7 > 0.35
        assert not result.fallback_penalty_applied


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
