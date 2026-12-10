# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: HTTP routes for studio-custom features, mounted by one marked line in main.py.

"""/api/custom/... routes.

GET  /api/custom/health                    -> {"custom": true, "features": [...]}
POST /api/custom/subtasks                  -> run a sub-task chat under a coordinator chat (waits for it)
GET  /api/custom/subtasks?parent_thread_id -> sub-tasks of a coordinator chat
GET  /api/custom/subtasks/{id}             -> one sub-task
POST /api/custom/subtasks/{id}/cancel      -> stop a running sub-task
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import get_current_subject

from custom.agents.engine import HelperConfig
from custom.subtasks.runner import SubtaskRunner
from custom.subtasks.store import SubtaskStore

logger = logging.getLogger(__name__)
router = APIRouter()

FEATURES = ["subtasks"]

_stores: dict[str, SubtaskStore] = {}
_stores_lock = threading.Lock()
_runners: dict[str, SubtaskRunner] = {}


def _store_for_current_account() -> SubtaskStore:
    from utils.paths import studio_db_path  # noqa: PLC0415 - Studio internals, resolved per call

    path = Path(studio_db_path()).parent / "studio_custom.db"
    key = str(path)
    with _stores_lock:
        store = _stores.get(key)
        if store is None:
            store = _stores[key] = SubtaskStore(path)
            try:
                n = store.mark_interrupted()
                if n:
                    logger.info("studio-custom: marked %d interrupted sub-task(s) as failed", n)
            except Exception:  # noqa: BLE001
                logger.exception("studio-custom: could not open %s", path)
        return store


def _base_url(request: Request) -> str:
    from utils.studio_tls import loopback_http_port  # noqa: PLC0415

    state = request.app.state
    port = loopback_http_port(state) or getattr(state, "server_port", None) or request.url.port or 8888
    return f"http://127.0.0.1:{port}"


def _runner(request: Request) -> SubtaskRunner:
    from utils.account_context import current_account  # noqa: PLC0415

    from custom.subtasks.studio_bridge import LiveStudioBridge  # noqa: PLC0415

    account = current_account()
    store = _store_for_current_account()
    base = HelperConfig.from_env()
    base.base_url = _base_url(request)
    with _stores_lock:
        runner = _runners.get(account.account_id)
        if runner is None or runner.store is not store:
            runner = SubtaskRunner(store, LiveStudioBridge(base.base_url, account), base)
            _runners[account.account_id] = runner
        else:
            runner.base_config = base
            runner.bridge = LiveStudioBridge(base.base_url, account)
    return runner


class SubtaskCreate(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    parent_thread_id: str = Field(min_length = 1)
    title: str = Field(default = "Sub-task", max_length = 200)
    instructions: str = Field(min_length = 1)
    max_tokens: Optional[int] = Field(default = None, ge = 16, le = 65536)
    thinking: Optional[bool] = None


@router.get("/health")
def custom_health(current_subject: str = Depends(get_current_subject)):
    return {"custom": True, "features": FEATURES}


@router.post("/subtasks")
def create_subtask(payload: SubtaskCreate, request: Request, current_subject: str = Depends(get_current_subject)):
    runner = _runner(request)
    try:
        return runner.run(
            payload.parent_thread_id,
            payload.title,
            payload.instructions,
            max_tokens = payload.max_tokens,
            thinking = payload.thinking,
        )
    except LookupError as exc:
        raise HTTPException(status_code = 404, detail = str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None


@router.get("/subtasks")
def list_subtasks(parent_thread_id: str, current_subject: str = Depends(get_current_subject)):
    return {"subtasks": _store_for_current_account().list_for_parent(parent_thread_id)}


@router.get("/subtasks/{subtask_id}")
def get_subtask(subtask_id: str, current_subject: str = Depends(get_current_subject)):
    row = _store_for_current_account().get(subtask_id)
    if row is None:
        raise HTTPException(status_code = 404, detail = "No such sub-task.")
    return row


@router.post("/subtasks/{subtask_id}/cancel")
def cancel_subtask(subtask_id: str, request: Request, current_subject: str = Depends(get_current_subject)):
    return {"cancelled": _runner(request).cancel(subtask_id)}


def mount(app) -> None:
    """Called from the single "# CUSTOM" line in studio/backend/main.py."""
    app.include_router(router, prefix = "/api/custom", tags = ["studio-custom"])
