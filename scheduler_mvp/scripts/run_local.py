#!/usr/bin/env python3
"""本地启动调度服务（需先启动 predictor 服务）。"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if __name__ == "__main__":
    import os

    import uvicorn

    from settings import settings

    # 压测时 load_test 每 ~10ms 会打 120+ 次 HTTP，默认 access log 会刷屏；设 SCHEDULER_ACCESS_LOG=0 关闭
    _al = os.environ.get("SCHEDULER_ACCESS_LOG", "1").strip().lower()
    access_log = _al not in ("0", "false", "no", "off")

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        access_log=access_log,
    )
