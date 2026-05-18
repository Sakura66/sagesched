/**
 * AIMD 拥塞控制器：基于延迟信号自动调整并发窗口。
 *
 * 不卡 → 窗口增大 → 等同于无限制
 * 卡了 → 窗口缩小 → 保护后端不崩
 *
 * 延迟基线自学习：用滑动窗口的历史平均延迟作为基线。
 */

export interface CongestionConfig {
  initialWindow: number;
  minWindow: number;
  maxWindow: number;
  /** actual/predicted < healthyRatio → healthy, expand */
  healthyRatio: number;
  /** actual/predicted > congestedRatio → congested, shrink */
  congestedRatio: number;
  additiveIncrease: number;
  multiplicativeDecrease: number;
  /** 前 N 个请求只学习基线，不调整窗口 */
  warmupCount: number;
  /** 连续健康 N 次后加速扩窗 */
  fastRecoveryStreak: number;
  fastRecoveryIncrease: number;
  /** 基线滑动窗口大小 */
  baselineWindowSize: number;
}

export const DEFAULT_CONFIG: CongestionConfig = {
  initialWindow: 20,
  minWindow: 1,
  maxWindow: 200,
  healthyRatio: 1.5,
  congestedRatio: 3.0,
  additiveIncrease: 1,
  multiplicativeDecrease: 0.5,
  warmupCount: 5,
  fastRecoveryStreak: 10,
  fastRecoveryIncrease: 3,
  baselineWindowSize: 50,
};

export type CongestionState = "warmup" | "healthy" | "stable" | "congested";

export class CongestionController {
  private window: number;
  private inflight = 0;
  private totalRequests = 0;
  private healthyStreak = 0;
  private state: CongestionState = "warmup";
  private latencyHistory: number[] = [];
  private readonly config: CongestionConfig;

  constructor(config: Partial<CongestionConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.window = this.config.initialWindow;
  }

  canSend(): boolean {
    return this.inflight < this.window;
  }

  onSend(): void {
    this.inflight++;
    this.totalRequests++;
  }

  onResponse(actualLatencyMs: number): void {
    this.inflight = Math.max(0, this.inflight - 1);

    // 自学习基线
    this.latencyHistory.push(actualLatencyMs);
    if (this.latencyHistory.length > this.config.baselineWindowSize) {
      this.latencyHistory.shift();
    }

    // warmup 阶段只收集基线
    if (this.totalRequests <= this.config.warmupCount) {
      this.state = "warmup";
      return;
    }

    const baseline = this.getBaseline();
    if (baseline <= 0) return;

    const ratio = actualLatencyMs / baseline;
    this.adjustWindow(ratio);
  }

  onError(): void {
    this.inflight = Math.max(0, this.inflight - 1);
    this.healthyStreak = 0;
    const oldWindow = this.window;
    this.window = Math.max(
      this.config.minWindow,
      Math.floor(this.window * this.config.multiplicativeDecrease)
    );
    this.state = "congested";
    console.log(
      `[congestion] error → window ${oldWindow}→${this.window}`
    );
  }

  /** 当前基线延迟（滑动窗口平均值） */
  private getBaseline(): number {
    if (this.latencyHistory.length === 0) return 0;
    const sum = this.latencyHistory.reduce((a, b) => a + b, 0);
    return sum / this.latencyHistory.length;
  }

  private adjustWindow(ratio: number): void {
    const cfg = this.config;
    const oldWindow = this.window;

    if (ratio < cfg.healthyRatio) {
      this.healthyStreak++;
      if (this.healthyStreak >= cfg.fastRecoveryStreak) {
        this.window = Math.min(cfg.maxWindow, this.window + cfg.fastRecoveryIncrease);
      } else {
        this.window = Math.min(cfg.maxWindow, this.window + cfg.additiveIncrease);
      }
      this.state = "healthy";
    } else if (ratio > cfg.congestedRatio) {
      this.healthyStreak = 0;
      this.window = Math.max(
        cfg.minWindow,
        Math.floor(this.window * cfg.multiplicativeDecrease)
      );
      this.state = "congested";
      console.log(
        `[congestion] ratio=${ratio.toFixed(2)} → window ${oldWindow}→${this.window}`
      );
    } else {
      this.healthyStreak = 0;
      this.state = "stable";
    }
  }

  stats(): Record<string, unknown> {
    return {
      window: this.window,
      inflight: this.inflight,
      state: this.state,
      totalRequests: this.totalRequests,
      healthyStreak: this.healthyStreak,
      baseline: Math.round(this.getBaseline()),
      observations: this.latencyHistory.length,
    };
  }
}
