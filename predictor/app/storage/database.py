"""SQLite 存储：history_requests。"""

import hashlib
import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


def _agent_dbg(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    """Legacy debug hook — now a no-op."""
    pass

SCHEMA = """
CREATE TABLE IF NOT EXISTS history_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    max_tokens INTEGER NOT NULL,
    temperature REAL NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    stream INTEGER NOT NULL,
    task_type TEXT NOT NULL,
    tenant_id TEXT,
    output_tokens INTEGER NOT NULL,
    ttft_ms INTEGER,
    total_latency_ms INTEGER,
    success INTEGER NOT NULL,
    timeout INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_history_prompt_hash ON history_requests(prompt_hash);
CREATE INDEX IF NOT EXISTS idx_history_model ON history_requests(model);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # WAL mode: crash-safe + concurrent readers don't block writers
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


class HistoryDatabase:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn = _connect(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self._migrate_schema()
        logger.info("SQLite schema ready at %s", self._db_path)

    def _migrate_schema(self) -> None:
        """为旧库追加列（幂等）。"""
        try:
            with self._lock:
                cur = self._conn.cursor()
                try:
                    cur.execute("PRAGMA table_info(history_requests)")
                    cols = {row[1] for row in cur.fetchall()}
                    if "tenant_id" not in cols:
                        cur.execute("ALTER TABLE history_requests ADD COLUMN tenant_id TEXT")
                        self._conn.commit()
                        logger.info("Migrated: added history_requests.tenant_id")
                    cur.execute(
                        "CREATE INDEX IF NOT EXISTS idx_history_tenant ON history_requests(tenant_id)"
                    )
                    self._conn.commit()
                finally:
                    cur.close()
        except Exception as e:
            logger.warning("Schema migration skipped or failed: %s", e)

    @contextmanager
    def cursor(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def insert_history(
        self,
        *,
        prompt: str,
        prompt_hash: str,
        prompt_tokens: int,
        max_tokens: int,
        temperature: float,
        provider: str,
        model: str,
        stream: bool,
        task_type: str,
        output_tokens: int,
        ttft_ms: Optional[int],
        total_latency_ms: Optional[int],
        success: bool,
        timeout: bool,
        tenant_id: Optional[str] = None,
    ) -> int:
        with self.cursor() as cur:
            cur.execute(
                """
                INSERT INTO history_requests (
                    prompt, prompt_hash, prompt_tokens, max_tokens, temperature,
                    provider, model, stream, task_type, tenant_id, output_tokens,
                    ttft_ms, total_latency_ms, success, timeout
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt,
                    prompt_hash,
                    prompt_tokens,
                    max_tokens,
                    temperature,
                    provider,
                    model,
                    1 if stream else 0,
                    task_type,
                    tenant_id,
                    output_tokens,
                    ttft_ms,
                    total_latency_ms,
                    1 if success else 0,
                    1 if timeout else 0,
                ),
            )
            row_id = int(cur.lastrowid)
        logger.debug("Inserted history id=%s", row_id)
        return row_id

    def get_rows_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        if not ids:
            return []
        params = tuple(int(x) for x in ids)
        placeholders = ",".join("?" * len(params))
        with self.cursor() as cur:
            cur.execute(
                f"SELECT * FROM history_requests WHERE id IN ({placeholders})",
                params,
            )
            rows = cur.fetchall()
        return [dict(r) for r in rows]

    def iter_all_for_rebuild(self) -> Iterator[tuple[int, str]]:
        """按 id 顺序产出 (id, prompt)，用于全量重建索引。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute("SELECT id, prompt FROM history_requests ORDER BY id ASC")
                rows = cur.fetchall()
            finally:
                cur.close()
        for row in rows:
            yield int(row[0]), str(row[1])

    def count(self) -> int:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute("SELECT COUNT(*) FROM history_requests")
                return int(cur.fetchone()[0])
            finally:
                cur.close()

    def fetch_rows_for_eval_replay(
        self,
        *,
        success_only: bool = True,
        order_by: str = "created_at ASC, id ASC",
    ) -> list[dict[str, Any]]:
        """按时间顺序拉取历史行，供评估与回放模拟器使用。"""
        allowed_order = {
            "created_at ASC, id ASC",
            "id ASC",
            "created_at DESC, id DESC",
        }
        if order_by not in allowed_order:
            order_by = "created_at ASC, id ASC"
        where = "WHERE success = 1" if success_only else ""
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    f"SELECT * FROM history_requests {where} ORDER BY {order_by}"
                )
                return [dict(r) for r in cur.fetchall()]
            finally:
                cur.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
