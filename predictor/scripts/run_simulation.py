#!/usr/bin/env python3
"""
回放模拟三种派发策略。示例：
  cd predictor && python scripts/run_simulation.py --db data/history.db --concurrency 4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(message)s")

from app.eval.evaluator import build_predictor_from_settings
from app.sim.replay_simulator import StrategyName, build_jobs_from_rows, run_strategy
from app.storage.database import HistoryDatabase
from app.scheduler.policies import SchedulerPolicy
from settings import settings

logger = logging.getLogger("run_simulation")


def main() -> None:
    p = argparse.ArgumentParser(description="历史请求回放模拟")
    p.add_argument("--db", type=Path, default=None, help="SQLite，默认 settings.db_path")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument(
        "--strategies",
        type=str,
        default="naive,fixed_concurrency,predicted_scheduler",
        help="逗号分隔",
    )
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--token-budget", type=int, default=12_000, help="inflight token 上限")
    p.add_argument("--risk-heavy", type=float, default=0.48)
    args = p.parse_args()

    db_path = (args.db or settings.db_path).resolve()
    parent = db_path.parent
    cfg = settings.model_copy(
        update={
            "db_path": db_path,
            "data_dir": parent,
            "faiss_index_path": parent / "faiss.index",
        }
    )

    db = HistoryDatabase(db_path)
    try:
        rows = db.fetch_rows_for_eval_replay(success_only=True)
    finally:
        db.close()

    if not rows:
        logger.error("无可用历史样本")
        sys.exit(1)

    jobs = build_jobs_from_rows(rows)
    predictor = build_predictor_from_settings(cfg)
    policy = SchedulerPolicy(
        inflight_token_budget=int(args.token_budget),
        risk_heavy_threshold=float(args.risk_heavy),
        simulator_v2_low_confidence=float(cfg.simulator_v2_low_confidence),
    )

    names = [s.strip() for s in args.strategies.split(",") if s.strip()]
    results = []
    try:
        for name in names:
            strat: StrategyName = name  # type: ignore[assignment]
            needs_pred = strat in ("predicted_scheduler", "predicted_scheduler_v2", "gittins_scheduler")
            m = run_strategy(
                jobs,
                strat,
                concurrency=args.concurrency,
                policy=policy,
                predictor=predictor if needs_pred else None,
            )
            results.append(m.to_dict())
    finally:
        predictor.db.close()

    out = {"db": str(db_path), "concurrency": args.concurrency, "results": results}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
