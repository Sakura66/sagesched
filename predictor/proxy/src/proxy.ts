/**
 * LLM Proxy：YAML 配置驱动，per-account 拥塞控制，自动路由。
 *
 * 用户请求 model="gpt-5.4-mini" → 从配置中找到所有能跑这个 model 的 deployment
 * → 选可用容量最大的 account → 转发 → 更新该 account 的拥塞状态。
 */

import { CongestionController, type CongestionConfig, DEFAULT_CONFIG } from "./congestion.js";
import { type ProxyConfig, type Deployment, chatPath, authHeader } from "./config.js";

interface ActiveDeployment {
  deployment: Deployment;
  controller: CongestionController;
}

export class LLMProxy {
  private accounts = new Map<string, ActiveDeployment>();
  private modelIndex: Map<string, string[]>; // modelName → accountIds
  private config: ProxyConfig;

  constructor(config: ProxyConfig) {
    this.config = config;
    this.modelIndex = new Map();

    for (const [modelName, indices] of config.modelIndex) {
      const accountIds: string[] = [];
      for (const idx of indices) {
        const dep = config.deployments[idx];
        if (!this.accounts.has(dep.accountId)) {
          this.accounts.set(dep.accountId, {
            deployment: dep,
            controller: new CongestionController({
              initialWindow: 20,
              maxWindow: 500,
            }),
          });
        }
        accountIds.push(dep.accountId);
      }
      this.modelIndex.set(modelName, accountIds);
    }
  }

  /**
   * 选最优 account：按 available_capacity × weight 排序。
   * 全满 → 等最先空出来的。
   */
  private async selectAccount(model: string): Promise<ActiveDeployment | null> {
    const accountIds = this.modelIndex.get(model);
    if (!accountIds?.length) return null;

    let best: ActiveDeployment | null = null;
    let bestScore = -1;

    for (const id of accountIds) {
      const ad = this.accounts.get(id)!;
      if (ad.controller.canSend()) {
        const stats = ad.controller.stats();
        const inflight = stats.inflight as number;
        const window = stats.window as number;
        const capacity = window - inflight;
        const score = capacity * ad.deployment.weight;
        if (score > bestScore) {
          bestScore = score;
          best = ad;
        }
      }
    }

    return best;
  }

  /** 等到有 account 可用 */
  private async waitForAccount(model: string, timeoutMs = 30_000): Promise<ActiveDeployment> {
    const start = Date.now();
    while (true) {
      const ad = await this.selectAccount(model);
      if (ad) return ad;
      if (Date.now() - start > timeoutMs) {
        throw new Error(`All accounts for model "${model}" are congested`);
      }
      await new Promise((r) => setTimeout(r, 100));
    }
  }

  /**
   * 代理一个 chat completion 请求。
   */
  async forward(
    method: string,
    path: string,
    headers: Record<string, string>,
    body: string | null,
  ): Promise<{ status: number; headers: Record<string, string>; body: string }> {
    // 从 body 提取 model
    let requestedModel = "";
    if (body) {
      try {
        const parsed = JSON.parse(body);
        requestedModel = parsed.model ?? "";
      } catch {}
    }

    if (!requestedModel) {
      return jsonResponse(400, { error: { message: "Missing 'model' in request body", type: "invalid_request" } });
    }

    // 查找 model：先精确匹配，再匹配通配 "*"
    let routeKey = requestedModel;
    if (!this.modelIndex.has(routeKey)) {
      if (this.modelIndex.has("*")) {
        routeKey = "*";
      } else {
        const available = Array.from(this.modelIndex.keys()).filter((k) => k !== "*");
        return jsonResponse(404, {
          error: {
            message: `Model "${requestedModel}" not found. Available: ${available.join(", ")}`,
            type: "model_not_found",
          },
        });
      }
    }

    // 路由到最优 account
    let ad: ActiveDeployment;
    try {
      ad = await this.waitForAccount(routeKey);
    } catch {
      return jsonResponse(429, {
        error: {
          message: "All accounts for this model are congested. Retry later.",
          type: "congestion_control",
        },
      });
    }

    const dep = ad.deployment;
    const ctrl = ad.controller;

    // 构造 upstream URL
    let upstreamUrl: string;
    if (dep.provider === "azure") {
      upstreamUrl = `${dep.apiBase.replace(/\/+$/, "")}${chatPath(dep.provider, requestedModel, dep.extra)}`;
    } else {
      // OpenAI-compatible: 去掉用户路径中的 /v1 前缀
      const cleanPath = path.startsWith("/v1") ? path.slice(3) : path;
      upstreamUrl = `${dep.apiBase.replace(/\/+$/, "")}${cleanPath}`;
    }

    // 构造 headers
    const fwdHeaders: Record<string, string> = {
      "Content-Type": "application/json",
      ...authHeader(dep.provider, dep.apiKey),
    };

    ctrl.onSend();
    const startTime = Date.now();

    try {
      const resp = await fetch(upstreamUrl, {
        method,
        headers: fwdHeaders,
        body: method !== "GET" ? body : undefined,
        signal: AbortSignal.timeout(180_000),
      });

      const respBody = await resp.text();
      const latencyMs = Date.now() - startTime;

      if (resp.ok) {
        ctrl.onResponse(latencyMs);
      } else if (resp.status === 429 || resp.status >= 500) {
        ctrl.onError();
      } else {
        ctrl.onResponse(latencyMs);
      }

      return {
        status: resp.status,
        headers: {
          "Content-Type": resp.headers.get("Content-Type") ?? "application/json",
          "X-LLM-Account": dep.accountId,
        },
        body: respBody,
      };
    } catch (err: any) {
      ctrl.onError();
      return jsonResponse(502, {
        error: {
          message: `Upstream error (${dep.accountId}): ${err.message ?? "unknown"}`,
          type: "upstream_error",
          account: dep.accountId,
        },
      });
    }
  }

  getStats(): Record<string, unknown> {
    const accountStats: Record<string, unknown>[] = [];
    let totalReqs = 0, totalSaved = 0;

    for (const [id, ad] of this.accounts) {
      const s = ad.controller.stats();
      accountStats.push({
        ...s,
        provider: ad.deployment.provider,
        model: ad.deployment.modelName,
        weight: ad.deployment.weight,
      });
      totalReqs += (s.totalRequests as number) || 0;
    }

    const models: Record<string, string[]> = {};
    for (const [model, ids] of this.modelIndex) {
      models[model] = ids;
    }

    return {
      models,
      accounts: accountStats,
      totalRequests: totalReqs,
      costPerFailure: this.config.settings.costPerFailedRequest,
    };
  }
}

function jsonResponse(status: number, body: unknown) {
  return {
    status,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}
