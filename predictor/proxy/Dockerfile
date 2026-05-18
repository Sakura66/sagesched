# syntax=docker/dockerfile:1
# ---- build stage: install all deps (including devDeps) and compile TS ----
FROM node:20-slim AS builder

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm ci 2>/dev/null || npm install

COPY tsconfig.json .
COPY src/ src/

RUN npx tsc

# ---- runtime stage: prod deps only ----
FROM node:20-slim AS runtime

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm ci --omit=dev 2>/dev/null || npm install --omit=dev

COPY --from=builder /app/dist ./dist
COPY llm-proxy.config.example.yaml ./

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD node -e "fetch('http://localhost:3000/health').then(r=>{if(!r.ok)process.exit(1)})" || exit 1

ENV LLM_PROXY_CONFIG=/app/config/llm-proxy.config.yaml

CMD ["node", "dist/index.js"]
