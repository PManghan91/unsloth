# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: HTTP routes for studio-custom features, mounted by one marked line in main.py.

"""/api/custom/... routes.

GET  /api/custom/health                     -> {"custom": true, "features": [...]}
POST /api/custom/subtasks                   -> run a sub-task chat under a coordinator chat (waits for it)
GET  /api/custom/subtasks?parent_thread_id  -> sub-tasks of a coordinator chat
GET  /api/custom/subtasks/{id}              -> one sub-task
POST /api/custom/subtasks/{id}/cancel       -> stop a running sub-task
GET  /api/custom/coordinator/state          -> sidebar data: coordinator chats, recent sub-task links, armed
GET  /api/custom/coordinator/{thread_id}    -> {"thread_id", "enabled"}
PUT  /api/custom/coordinator/{thread_id}    -> switch Coordinator mode on/off for a chat
PUT  /api/custom/coordinator/{thread_id}/red-team -> switch the tree's red-teamer on/off (default on)
PUT  /api/custom/coordinator-arm            -> switch it on for the next new chat (no id yet); {red_team} too
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import get_current_subject

from custom import state

logger = logging.getLogger(__name__)
router = APIRouter()

FEATURES = ["subtasks", "coordinator", "subtask-tools", "red-team", "shared-folder"]


def _runner(request: Request):
    return state.runner(request.app, request.url.port)


class SubtaskCreate(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    parent_thread_id: str = Field(min_length = 1)
    title: str = Field(default = "Sub-task", max_length = 200)
    instructions: str = Field(min_length = 1)
    max_tokens: Optional[int] = Field(default = None, ge = 16, le = 65536)
    thinking: Optional[bool] = None


class Switch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    enabled: bool


class ArmSwitch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    enabled: Optional[bool] = None
    red_team: Optional[bool] = None


@router.get("/health")
def custom_health(current_subject: str = Depends(get_current_subject)):
    from custom.shared_sandbox import shared_name

    # shared_folder: the one tool folder every chat uses, or null when each chat has its own.
    return {"custom": True, "features": FEATURES, "shared_folder": shared_name()}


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
    return {"subtasks": state.store().list_for_parent(parent_thread_id)}


@router.get("/subtasks/{subtask_id}")
def get_subtask(subtask_id: str, current_subject: str = Depends(get_current_subject)):
    row = state.store().get(subtask_id)
    if row is None:
        raise HTTPException(status_code = 404, detail = "No such sub-task.")
    return row


@router.post("/subtasks/{subtask_id}/cancel")
def cancel_subtask(subtask_id: str, request: Request, current_subject: str = Depends(get_current_subject)):
    if state.store().get(subtask_id) is None:
        raise HTTPException(status_code = 404, detail = "No such sub-task.")
    return {"cancelled": _runner(request).cancel(subtask_id)}


@router.get("/coordinator/state")
def coordinator_state(current_subject: str = Depends(get_current_subject)):
    st = state.store()
    return {
        "coordinators": st.coordinators(),
        "red_team_off": st.red_team_off_list(),
        "subtasks": st.list_recent(),
        "armed": st.is_armed(),
        "armed_red_team": st.armed_red_team(),
    }


@router.put("/coordinator-arm")
def arm_coordinator(payload: ArmSwitch, current_subject: str = Depends(get_current_subject)):
    st = state.store()
    if payload.red_team is not None:
        st.set_armed_red_team(payload.red_team)
    if payload.enabled is not None:
        st.set_armed(payload.enabled)
    return {"armed": st.is_armed(), "red_team": st.armed_red_team()}


@router.get("/coordinator/{thread_id}")
def get_coordinator(thread_id: str, current_subject: str = Depends(get_current_subject)):
    st = state.store()
    return {"thread_id": thread_id, "enabled": st.is_coordinator(thread_id), "red_team": st.red_team_on(thread_id)}


@router.put("/coordinator/{thread_id}/red-team")
def set_red_team(thread_id: str, payload: Switch, current_subject: str = Depends(get_current_subject)):
    return {"thread_id": thread_id, "red_team": state.store().set_red_team(thread_id, payload.enabled)}


@router.put("/coordinator/{thread_id}")
def set_coordinator(thread_id: str, payload: Switch, current_subject: str = Depends(get_current_subject)):
    return {"thread_id": thread_id, "enabled": state.store().set_coordinator(thread_id, payload.enabled)}


def mount(app) -> None:
    """Called from the single "# CUSTOM" line in studio/backend/main.py."""
    app.include_router(router, prefix = "/api/custom", tags = ["studio-custom"])
