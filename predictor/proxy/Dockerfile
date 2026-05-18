FROM node:20-slim

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm ci --omit=dev 2>/dev/null || npm install --omit=dev

COPY tsconfig.json .
COPY src/ src/

RUN npx tsc

COPY llm-proxy.config.example.yaml llm-proxy.config.example.yaml

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD node -e "fetch('http://localhost:3000/health').then(r=>{if(!r.ok)process.exit(1)})" || exit 1

ENV LLM_PROXY_CONFIG=/app/config/llm-proxy.config.yaml

CMD ["node", "dist/index.js"]
