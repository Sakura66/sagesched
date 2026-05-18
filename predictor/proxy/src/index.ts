#!/usr/bin/env node
/**
 * LLM Load Balancer — YAML 配置驱动。
 *
 * 用法：
 *   1. cp llm-proxy.config.example.yaml llm-proxy.config.yaml
 *   2. 填入你的 API keys（或用 ${ENV_VAR} 引用环境变量）
 *   3. npx llm-proxy
 *
 * 用户侧：
 *   baseURL = "http://localhost:3000/v1"
 *   model = "gpt-5.4-mini"  // 配置里定义的 model_name
 */

import * as http from "node:http";
import { loadConfig } from "./config.js";
import { LLMProxy } from "./proxy.js";

const PORT = parseInt(process.env.LLM_PROXY_PORT ?? "3000", 10);
const config = loadConfig();
const proxy = new LLMProxy(config);

function readBody(req: http.IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf-8")));
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  const url = req.url ?? "/";
  const method = req.method ?? "GET";

  // Health
  if (url === "/health") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok" }));
    return;
  }

  // Stats / Dashboard
  if (url.startsWith("/_stats")) {
    const token = new URL(url, "http://x").searchParams.get("token");
    if (config.settings.dashboardToken && token !== config.settings.dashboardToken) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "Unauthorized" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(proxy.getStats(), null, 2));
    return;
  }

  // Proxy all other requests
  const body = method !== "GET" ? await readBody(req) : null;
  const headers: Record<string, string> = {};
  for (const [k, v] of Object.entries(req.headers)) {
    if (typeof v === "string") headers[k] = v;
  }

  const result = await proxy.forward(method, url, headers, body);
  res.writeHead(result.status, result.headers);
  res.end(result.body);
});

server.listen(PORT, () => {
  const models = Array.from(config.modelIndex.keys());
  console.log(`
┌──────────────────────────────────────────────┐
│  LLM Load Balancer                           │
│  http://localhost:${PORT}                       │
│                                              │
│  Models: ${models.join(", ").slice(0, 36).padEnd(36)}│
│  Accounts: ${config.deployments.length.toString().padEnd(34)}│
│                                              │
│  baseURL: http://localhost:${PORT}/v1            │
│  Stats:   http://localhost:${PORT}/_stats         │
└──────────────────────────────────────────────┘
  `);
});
