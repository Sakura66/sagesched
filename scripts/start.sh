#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
  cat <<EOF
Usage: $(basename "$0") [COMMAND]

Commands:
  all         Start predictor + scheduler + proxy (default)
  predictor   Start predictor only (port 8000)
  scheduler   Start scheduler only (port 8010)
  proxy       Start LLM proxy only (port 3000)
  docker      Start all services via Docker Compose
  stop        Stop Docker Compose services

Environment:
  Set PREDICTOR_PORT, SCHEDULER_PORT, PROXY_PORT to override defaults.
EOF
}

start_predictor() {
  local port="${PREDICTOR_PORT:-8000}"
  echo "Starting Predictor on :${port} ..."
  cd "$ROOT/predictor"
  if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
  fi
  .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$port" &
  echo "  PID=$!"
}

start_scheduler() {
  local port="${SCHEDULER_PORT:-8010}"
  echo "Starting Scheduler on :${port} ..."
  cd "$ROOT/scheduler_mvp"
  if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
  fi
  .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$port" &
  echo "  PID=$!"
}

start_proxy() {
  local port="${PROXY_PORT:-3000}"
  echo "Starting LLM Proxy on :${port} ..."
  cd "$ROOT/predictor/proxy"
  if [ ! -d "node_modules" ]; then
    npm install --silent
  fi
  if [ ! -d "dist" ]; then
    npx tsc
  fi
  LLM_PROXY_PORT="$port" node dist/index.js &
  echo "  PID=$!"
}

CMD="${1:-all}"
case "$CMD" in
  all)
    start_predictor
    sleep 3
    start_scheduler
    start_proxy
    echo ""
    echo "All services started. Press Ctrl+C to stop."
    wait
    ;;
  predictor)  start_predictor; wait ;;
  scheduler)  start_scheduler; wait ;;
  proxy)      start_proxy; wait ;;
  docker)
    cd "$ROOT"
    docker compose up --build -d
    echo "Services started. Use 'docker compose logs -f' to follow."
    ;;
  stop)
    cd "$ROOT"
    docker compose down
    ;;
  -h|--help|help) usage ;;
  *)
    echo "Unknown command: $CMD"
    usage
    exit 1
    ;;
esac
