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
    tools_used TEXT,
    review_status TEXT,
    review_text TEXT,
    corrects_id TEXT,
    created_at INTEGER NOT NULL,
    finished_at INTEGER
);
CREATE INDEX IF NOT EXISTS subtasks_parent ON subtasks(parent_thread_id, created_at);
CREATE INDEX IF NOT EXISTS subtasks_child ON subtasks(child_thread_id);
CREATE TABLE IF NOT EXISTS coordinators (
    thread_id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL,
    red_team INTEGER NOT NULL DEFAULT 1,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS custom_flags (
    name TEXT PRIMARY KEY,
    value INTEGER,
    updated_at INTEGER NOT NULL
);
"""

# Columns the sidebar needs; the result text stays out of the poll.
_LINK_COLUMNS = (
    "id, parent_thread_id, child_thread_id, title, status, error, tools_used, review_status, review_text, "
    "corrects_id, created_at, finished_at"
)

_COLUMNS = (
    "id", "parent_thread_id", "child_thread_id", "title", "instructions", "status", "result", "error",
    "model", "prompt_tokens", "completion_tokens", "elapsed_s", "transcript_path", "tools_used", "review_status",
    "review_text", "corrects_id", "created_at",
    "finished_at",
)

# Columns added after a table was first created: (name, SQL type).
_ADDED_COLUMNS = (
    ("subtasks", "tools_used", "TEXT"),
    ("subtasks", "review_status", "TEXT"),
    ("subtasks", "review_text", "TEXT"),
    ("subtasks", "corrects_id", "TEXT"),  # the sub-task this one redoes (coordinator correction)
    ("coordinators", "red_team", "INTEGER NOT NULL DEFAULT 1"),
)

# Red-team review of a sub-task's result (task 6).
REVIEW_STATUSES = ("reviewing", "passed", "flagged", "error", "cancelled")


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
                    for table, name, sql_type in _ADDED_COLUMNS:
                        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                        if name not in have:
                            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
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
        if fields.get("review_status") is not None and fields["review_status"] not in REVIEW_STATUSES:
            raise ValueError(f"unknown review status {fields['review_status']!r}")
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

    def list_recent(self, limit: int = 500) -> list[dict]:
        """Newest sub-tasks first, without their results (the sidebar polls this)."""
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT {_LINK_COLUMNS} FROM subtasks ORDER BY created_at DESC, rowid DESC LIMIT ?", (int(limit),)
            ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ coordinator switch

    def set_coordinator(self, thread_id: str, enabled: bool) -> bool:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO coordinators (thread_id, enabled, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at",
                (thread_id, 1 if enabled else 0, now_ms()),
            )
            conn.commit()
        finally:
            conn.close()
        return bool(enabled)

    def is_coordinator(self, thread_id: Optional[str]) -> bool:
        if not thread_id:
            return False
        conn = self._connect()
        try:
            row = conn.execute("SELECT enabled FROM coordinators WHERE thread_id = ?", (thread_id,)).fetchone()
        finally:
            conn.close()
        return bool(row and row["enabled"])

    def coordinators(self) -> list[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT thread_id FROM coordinators WHERE enabled = 1").fetchall()
        finally:
            conn.close()
        return [r["thread_id"] for r in rows]

    # "Arm": Coordinator switched on in a new chat that has no id yet. The next new chat's first
    # message claims it. It lapses after ARM_TTL_MS so a forgotten switch can't catch a later chat.
    ARM_TTL_MS = 10 * 60 * 1000

    def set_armed(self, armed: bool) -> bool:
        conn = self._connect()
        try:
            if armed:
                conn.execute(
                    "INSERT INTO custom_flags (name, value, updated_at) VALUES ('coordinator_armed', 1, ?) "
                    "ON CONFLICT(name) DO UPDATE SET value = 1, updated_at = excluded.updated_at",
                    (now_ms(),),
                )
            else:
                conn.execute("DELETE FROM custom_flags WHERE name = 'coordinator_armed'")
            conn.commit()
        finally:
            conn.close()
        return bool(armed)

    def is_armed(self) -> bool:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT updated_at FROM custom_flags WHERE name = 'coordinator_armed' AND value = 1"
            ).fetchone()
        finally:
            conn.close()
        return bool(row) and now_ms() - int(row["updated_at"]) < self.ARM_TTL_MS

    def claim_arm(self, thread_id: str) -> bool:
        """Atomically: if armed (and not lapsed), disarm and switch this chat on."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "DELETE FROM custom_flags WHERE name = 'coordinator_armed' AND value = 1 AND updated_at > ?",
                (now_ms() - self.ARM_TTL_MS,),
            )
            claimed = cur.rowcount > 0
            if claimed:
                row = conn.execute("SELECT value FROM custom_flags WHERE name = 'coordinator_armed_red_team'").fetchone()
                red = 1 if row is None or row["value"] else 0
                conn.execute("DELETE FROM custom_flags WHERE name = 'coordinator_armed_red_team'")
                conn.execute(
                    "INSERT INTO coordinators (thread_id, enabled, red_team, updated_at) VALUES (?, 1, ?, ?) "
                    "ON CONFLICT(thread_id) DO UPDATE SET enabled = 1, red_team = excluded.red_team, "
                    "updated_at = excluded.updated_at",
                    (thread_id, red, now_ms()),
                )
            conn.commit()
            return claimed
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------ red team (task 6)

    def set_red_team(self, thread_id: str, enabled: bool) -> bool:
        """Per coordinator tree. Creates the row (switch off) if the chat isn't a coordinator yet."""
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO coordinators (thread_id, enabled, red_team, updated_at) VALUES (?, 0, ?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET red_team = excluded.red_team, updated_at = excluded.updated_at",
                (thread_id, 1 if enabled else 0, now_ms()),
            )
            conn.commit()
        finally:
            conn.close()
        return bool(enabled)

    def red_team_on(self, thread_id: Optional[str]) -> bool:
        """On by default: every coordinator tree gets a red-teamer unless switched off."""
        if not thread_id:
            return False
        conn = self._connect()
        try:
            row = conn.execute("SELECT red_team FROM coordinators WHERE thread_id = ?", (thread_id,)).fetchone()
        finally:
            conn.close()
        return True if row is None else bool(row["red_team"])

    def red_team_off_list(self) -> list[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT thread_id FROM coordinators WHERE red_team = 0").fetchall()
        finally:
            conn.close()
        return [r["thread_id"] for r in rows]

    def set_armed_red_team(self, enabled: bool) -> bool:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO custom_flags (name, value, updated_at) VALUES ('coordinator_armed_red_team', ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (1 if enabled else 0, now_ms()),
            )
            conn.commit()
        finally:
            conn.close()
        return bool(enabled)

    def armed_red_team(self) -> bool:
        conn = self._connect()
        try:
            row = conn.execute("SELECT value FROM custom_flags WHERE name = 'coordinator_armed_red_team'").fetchone()
        finally:
            conn.close()
        return True if row is None else bool(row["value"])
