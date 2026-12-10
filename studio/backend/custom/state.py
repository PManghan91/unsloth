# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth.

"""Per-account store and runner, shared by the HTTP routes and the coordinator tools.

The routes have a Request; the coordinator tools run inside Studio's tool loop and do not, so the
app is remembered when the routes are mounted and the loopback URL is read from it.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

from custom.agents.engine import HelperConfig
from custom.subtasks.runner import SubtaskRunner
from custom.subtasks.store import SubtaskStore

logger = logging.getLogger(__name__)

_app = None
_stores: dict[str, SubtaskStore] = {}
_runners: dict[str, SubtaskRunner] = {}
_lock = threading.Lock()


def set_app(app) -> None:
    global _app
    _app = app


def base_url(app = None, fallback_port: Optional[int] = None) -> str:
    app = app or _app
    port = None
    if app is not None:
        from utils.studio_tls import loopback_http_port  # noqa: PLC0415 - Studio internals

        state = app.state
        port = loopback_http_port(state) or getattr(state, "server_port", None)
    return f"http://127.0.0.1:{port or fallback_port or 8888}"


def store() -> SubtaskStore:
    """The current account's store (studio_custom.db beside its studio.db)."""
    from utils.paths import studio_db_path  # noqa: PLC0415 - resolved per call: it is per account

    path = Path(studio_db_path()).parent / "studio_custom.db"
    key = str(path)
    with _lock:
        found = _stores.get(key)
        if found is None:
            found = _stores[key] = SubtaskStore(path)
            try:
                n = found.mark_interrupted()
                if n:
                    logger.info("studio-custom: marked %d interrupted sub-task(s) as failed", n)
            except Exception:  # noqa: BLE001
                logger.exception("studio-custom: could not open %s", path)
        return found


def runner(app = None, fallback_port: Optional[int] = None) -> SubtaskRunner:
    from utils.account_context import current_account  # noqa: PLC0415

    from custom.subtasks.studio_bridge import LiveStudioBridge  # noqa: PLC0415

    account = current_account()
    st = store()
    base = HelperConfig.from_env()
    base.base_url = base_url(app, fallback_port)
    with _lock:
        found = _runners.get(account.account_id)
        if found is None or found.store is not st:
            found = SubtaskRunner(st, LiveStudioBridge(base.base_url, account), base)
            _runners[account.account_id] = found
        else:
            found.base_config = base
            found.bridge = LiveStudioBridge(base.base_url, account)
    return found


def find_running(subtask_id: str) -> Optional[SubtaskRunner]:
    """The runner (any account) that is running this sub-task right now."""
    with _lock:
        runners = list(_runners.values())
    for r in runners:
        if subtask_id in r.running_ids():
            return r
    return None


def workspace_for(thread_id: str) -> str:
    """The coordinator chat's tool workspace (same rule as the chat page)."""
    from storage import studio_db  # noqa: PLC0415

    from custom.subtasks.runner import sandbox_session_for  # noqa: PLC0415

    row = studio_db.get_chat_thread(thread_id) or {}
    return sandbox_session_for(thread_id, row.get("projectId") or row.get("project_id"))


def red_teamer(app = None):
    from custom.coordinator.red_team import RedTeamer  # noqa: PLC0415

    r = runner(app)
    return RedTeamer(r.bridge, r.base_config)
