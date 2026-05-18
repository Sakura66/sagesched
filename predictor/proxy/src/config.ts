/**
 * 配置加载：读 YAML → 解析 env vars → 输出 deployment 列表。
 */

import * as fs from "node:fs";
import * as path from "node:path";
import * as yaml from "js-yaml";

export interface Deployment {
  modelName: string;
  provider: string;
  apiKey: string;
  apiBase: string;
  accountId: string;
  weight: number;
  /** provider 特有配置（azure 的 api_version, vertex 的 credentials 等） */
  extra: Record<string, unknown>;
}

export interface ProxySettings {
  dashboardToken: string;
  costPerFailedRequest: number;
}

export interface ProxyConfig {
  settings: ProxySettings;
  deployments: Deployment[];
  /** modelName → [deployment indices] */
  modelIndex: Map<string, number[]>;
}

/** 替换字符串中的 ${VAR} 和 ${VAR:=default} */
function resolveEnv(value: unknown): unknown {
  if (typeof value === "string") {
    return value.replace(/\$\{([^}]+)\}/g, (_, expr: string) => {
      const [varName, defaultVal] = expr.split(":=");
      return process.env[varName.trim()] ?? defaultVal?.trim() ?? "";
    });
  }
  if (Array.isArray(value)) return value.map(resolveEnv);
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = resolveEnv(v);
    }
    return out;
  }
  return value;
}

/** provider 类型 → upstream base URL 的默认值 */
const DEFAULT_BASES: Record<string, string> = {
  openai: "https://api.openai.com/v1",
  gemini: "https://generativelanguage.googleapis.com/v1beta",
  seedance: "https://ark.cn-beijing.volces.com/api/v3",
};

/** provider → chat completions 的路径 */
export function chatPath(provider: string, requestedModel: string, extra: Record<string, unknown>): string {
  switch (provider) {
    case "azure": {
      const dep = extra.deployment_name || requestedModel || "";
      const ver = extra.api_version || "2024-12-01-preview";
      return `/openai/deployments/${dep}/chat/completions?api-version=${ver}`;
    }
    case "vertex": {
      const project = extra.vertex_project || "";
      const location = extra.vertex_location || "us-central1";
      const model = extra.model || "";
      return `/v1/projects/${project}/locations/${location}/publishers/google/models/${model}:generateContent`;
    }
    default:
      return "/chat/completions";
  }
}

/** provider → auth header */
export function authHeader(provider: string, apiKey: string): Record<string, string> {
  if (provider === "azure") {
    return { "api-key": apiKey };
  }
  if (provider === "gemini") {
    return { "x-goog-api-key": apiKey };
  }
  return { Authorization: `Bearer ${apiKey}` };
}

/**
 * 从环境变量自动发现 provider 账号。
 * 支持：AZURE_OPENAI_API_KEY{,_02,_03,...}, SEEDANCE_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY
 * 不需要 YAML，不需要手动配置 account_id 或 weight。
 */
function autoDiscoverFromEnv(): Deployment[] {
  const deployments: Deployment[] = [];

  // Azure：扫描 AZURE_OPENAI_API_KEY, _02, _03, ...
  const azureSuffixes = ["", "_02", "_03", "_04", "_05", "_06", "_07", "_08", "_09", "_10"];
  for (const suffix of azureSuffixes) {
    const apiKey = process.env[`AZURE_OPENAI_API_KEY${suffix}`];
    const endpoint = process.env[`AZURE_OPENAI_ENDPOINT${suffix}`];
    if (!apiKey || !endpoint) continue;

    // Azure 是通配的：用户请求什么 model 就转发什么
    // model_name 设为 "*" 表示接受所有 model
    deployments.push({
      modelName: "*",
      provider: "azure",
      apiKey,
      apiBase: endpoint.replace(/\/?$/, ""),
      accountId: `azure${suffix || "-01"}`,
      weight: 1,
      extra: { api_version: process.env.AZURE_API_VERSION ?? "2024-12-01-preview" },
    });
  }

  // OpenAI
  const openaiKey = process.env.OPENAI_API_KEY || process.env.GPT_API_KEY;
  if (openaiKey) {
    deployments.push({
      modelName: "*",
      provider: "openai",
      apiKey: openaiKey,
      apiBase: "https://api.openai.com/v1",
      accountId: "openai",
      weight: 1,
      extra: {},
    });
  }

  // Seedance / Doubao
  const seedKey = process.env.SEEDANCE_API_KEY || process.env.DOUBAO_API_KEY;
  if (seedKey) {
    const base = process.env.SEEDANCE_BASE_URL || process.env.DOUBAO_BASE_URL || "https://ark.cn-beijing.volces.com/api/v3";
    deployments.push({
      modelName: "*",
      provider: "seedance",
      apiKey: seedKey,
      apiBase: base,
      accountId: "seedance",
      weight: 1,
      extra: {},
    });
  }

  // Gemini（多 key）
  const geminiSuffixes = ["", "_02", "_03"];
  for (const suffix of geminiSuffixes) {
    const key = process.env[`GEMINI_API_KEY${suffix}`];
    if (!key) continue;
    deployments.push({
      modelName: "*",
      provider: "gemini",
      apiKey: key,
      apiBase: "https://generativelanguage.googleapis.com/v1beta",
      accountId: `gemini${suffix || "-01"}`,
      weight: 1,
      extra: {},
    });
  }

  return deployments;
}

export function loadConfig(configPath?: string): ProxyConfig {
  const p = configPath ?? process.env.LLM_PROXY_CONFIG;

  const settings: ProxySettings = {
    dashboardToken: process.env.LLM_DASHBOARD_TOKEN ?? "",
    costPerFailedRequest: parseFloat(process.env.LLM_COST_PER_FAILED_REQUEST ?? "3.50"),
  };

  let deployments: Deployment[] = [];
  const modelIndex = new Map<string, number[]>();

  // 优先用 YAML，没有则自动从 env 发现
  if (p && fs.existsSync(p)) {
    const raw = yaml.load(fs.readFileSync(p, "utf-8")) as Record<string, unknown>;
    const resolved = resolveEnv(raw) as Record<string, unknown>;

    const settingsRaw = (resolved.settings ?? {}) as Record<string, unknown>;
    settings.dashboardToken = String(settingsRaw.dashboard_token ?? settings.dashboardToken);
    settings.costPerFailedRequest = parseFloat(String(settingsRaw.cost_per_failed_request ?? settings.costPerFailedRequest));

    const deploymentsRaw = (resolved.deployments ?? []) as Record<string, unknown>[];
    for (const d of deploymentsRaw) {
      const apiKey = String(d.api_key ?? "");
      if (!apiKey) continue;
      const apiBase = String(d.api_base ?? "");
      // 自动识别 provider：从 api_base URL 推断
      let provider = String(d.provider ?? "openai");
      if (apiBase.includes(".openai.azure.com")) provider = "azure";
      else if (apiBase.includes("ark.cn-beijing.volces.com")) provider = "seedance";
      else if (apiBase.includes("generativelanguage.googleapis.com")) provider = "gemini";
      else if (apiBase.includes("api.openai.com")) provider = "openai";

      deployments.push({
        modelName: String(d.model_name ?? "*"),
        provider,
        apiKey,
        apiBase: apiBase || (DEFAULT_BASES[provider] ?? ""),
        accountId: String(d.account_id || `${provider}-${deployments.length}`),
        weight: Number(d.weight ?? 1),
        extra: d as Record<string, unknown>,
      });
    }
    console.log(`Loaded config from ${p}`);
  } else {
    deployments = autoDiscoverFromEnv();
    if (deployments.length === 0) {
      console.error("No providers found. Set AZURE_OPENAI_API_KEY / OPENAI_API_KEY / SEEDANCE_API_KEY env vars, or provide a YAML config via LLM_PROXY_CONFIG.");
      process.exit(1);
    }
    console.log("Auto-discovered providers from env vars:");
  }

  // 建索引
  for (let i = 0; i < deployments.length; i++) {
    const mn = deployments[i].modelName;
    const indices = modelIndex.get(mn) ?? [];
    indices.push(i);
    modelIndex.set(mn, indices);
  }

  // 打印
  const byProvider = new Map<string, string[]>();
  for (const d of deployments) {
    const list = byProvider.get(d.provider) ?? [];
    list.push(d.accountId);
    byProvider.set(d.provider, list);
  }
  for (const [prov, accounts] of byProvider) {
    console.log(`  ${prov}: ${accounts.join(", ")}`);
  }

  return { settings, deployments, modelIndex };
}
