#!/usr/bin/env python3
"""
离线评估 predictor。示例：
  cd predictor && python scripts/run_evaluation.py --sqlite data/history.db
  python scripts/run_evaluation.py --sqlite data/history.db --strict-replay \\
    --json-out reports/eval_strict.json --markdown-out reports/eval_strict.md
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

from app.eval.evaluator import EvalReport, evaluate_from_sources
from settings import settings

logger = logging.getLogger("run_evaluation")


def main() -> None:
    p = argparse.ArgumentParser(description="离线评估 predictor")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sqlite", type=Path, help="history.db 路径")
    g.add_argument("--csv", type=Path, help="含 prompt,output_tokens 等的 CSV")
    p.add_argument(
        "--include-failed",
        action="store_true",
        help="包含 success=0 的样本（默认仅成功）",
    )
    p.add_argument("--json-out", type=Path, default=None, help="写入 JSON 报告")
    p.add_argument("--markdown-out", type=Path, default=None, help="写入 Markdown 报告")
    p.add_argument(
        "--strict-replay",
        action="store_true",
        help="严格时间序 replay（无自引用泄漏）；推荐用于可信离线评估",
    )
    args = p.parse_args()

    cfg = settings
    if args.sqlite is not None:
        dbp = args.sqlite.resolve()
        parent = dbp.parent
        cfg = settings.model_copy(
            update={
                "db_path": dbp,
                "data_dir": parent,
                "faiss_index_path": parent / "faiss.index",
            }
        )
    report: EvalReport = evaluate_from_sources(
        sqlite_path=args.sqlite,
        csv_path=args.csv,
        success_only=not args.include_failed,
        cfg=cfg,
        strict_replay=args.strict_replay,
    )
    d = report.to_dict()
    print(json.dumps(d, ensure_ascii=False, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Wrote %s", args.json_out)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(report.to_markdown(), encoding="utf-8")
        logger.info("Wrote %s", args.markdown_out)


if __name__ == "__main__":
    main()
