# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth.

"""Parent/child links for sub-task chats, kept in our own SQLite file.

Studio's chat tables are not touched: a sub-task is an ordinary Studio chat, and this table only
records which coordinator chat it belongs to and how its run went. The file sits next to the
account's Studio database, so every account gets its own.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

STATUSES = ("queued", "running", "done", "failed", "cancelled", "timeout")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS subtasks (
    id TEXT PRIMARY KEY,
    parent_thread_id TEXT NOT NULL,
    child_thread_id TEXT,
    title TEXT NOT NULL,
    instructions TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    error TEXT,
    model TEXT,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    elapsed_s REAL DEFAULT 0,
    transcript_path TEXT,
    created_at INTEGER NOT NULL,
    finished_at INTEGER
);
CREATE INDEX IF NOT EXISTS subtasks_parent ON subtasks(parent_thread_id, created_at);
CREATE INDEX IF NOT EXISTS subtasks_child ON subtasks(child_thread_id);
"""

_COLUMNS = (
    "id", "parent_thread_id", "child_thread_id", "title", "instructions", "status", "result", "error",
    "model", "prompt_tokens", "completion_tokens", "elapsed_s", "transcript_path", "created_at", "finished_at",
)


def now_ms() -> int:
    return int(time.time() * 1000)


class SubtaskStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._init_lock = threading.Lock()
        self._ready = False

    def _connect(self) -> sqlite3.Connection:
        if not self._ready:
            self.path.parent.mkdir(parents = True, exist_ok = True)
        conn = sqlite3.connect(str(self.path), timeout = 10)
        conn.row_factory = sqlite3.Row
        if not self._ready:
            with self._init_lock:
                if not self._ready:
                    conn.executescript(_SCHEMA)
                    conn.commit()
                    self._ready = True
        return conn

    def create(self, parent_thread_id: str, title: str, instructions: str) -> dict:
        row = {
            "id": uuid.uuid4().hex[:16],
            "parent_thread_id": parent_thread_id,
            "title": title,
            "instructions": instructions,
            "status": "queued",
            "created_at": now_ms(),
        }
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO subtasks (id, parent_thread_id, title, instructions, status, created_at) "
                "VALUES (:id, :parent_thread_id, :title, :instructions, :status, :created_at)",
                row,
            )
            conn.commit()
        finally:
            conn.close()
        return self.get(row["id"])

    def update(self, subtask_id: str, **fields) -> dict:
        bad = set(fields) - set(_COLUMNS) - {"id"}
        if bad:
            raise ValueError(f"unknown subtask fields: {sorted(bad)}")
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError(f"unknown status {fields['status']!r}")
        if fields:
            sets = ", ".join(f"{k} = :{k}" for k in fields)
            conn = self._connect()
            try:
                conn.execute(f"UPDATE subtasks SET {sets} WHERE id = :_id", {**fields, "_id": subtask_id})
                conn.commit()
            finally:
                conn.close()
        return self.get(subtask_id)

    def get(self, subtask_id: str) -> Optional[dict]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM subtasks WHERE id = ?", (subtask_id,)).fetchone()
        finally:
            conn.close()
        return dict(row) if row else None

    def list_for_parent(self, parent_thread_id: str) -> list[dict]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM subtasks WHERE parent_thread_id = ? ORDER BY created_at, rowid", (parent_thread_id,)
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    def parent_of(self, child_thread_id: str) -> Optional[str]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT parent_thread_id FROM subtasks WHERE child_thread_id = ?", (child_thread_id,)
            ).fetchone()
        finally:
            conn.close()
        return row["parent_thread_id"] if row else None

    def mark_interrupted(self) -> int:
        """At startup: runs left 'queued'/'running' by a restart can never finish."""
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE subtasks SET status = 'failed', error = 'Interrupted by a Studio restart.', "
                "finished_at = ? WHERE status IN ('queued', 'running')",
                (now_ms(),),
            )
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()
