# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth.

"""Runs a sub-task as a real Studio chat.

Flow for one sub-task:
  1. record it (status queued) under its coordinator chat;
  2. create an ordinary Studio chat for it (same project as the coordinator), titled "↳ <title>";
  3. run the instructions through the helper engine (one at a time, budget, timeout, cancel);
  4. save the instructions and the answer as that chat's first two messages, so you can open the
     chat, read it, and keep chatting in it like any other;
  5. update the record (done / failed / cancelled / timeout) and return it.

Everything that touches Studio internals sits behind ``StudioBridge`` so it can be faked in tests
and fixed in one place after an upstream change.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

from custom.agents.engine import HelperConfig, HelperEngine, HelperResult
from custom.subtasks.store import SubtaskStore, now_ms

SUBTASK_SYSTEM_PROMPT = (
    "You are working on one sub-task handed to you by a coordinator. Do the sub-task fully and "
    "carefully, using only the instructions and material provided. Finish with the complete result. "
    "Do not ask questions back; if something essential is missing, say exactly what in one sentence "
    "at the end."
)

SUBTASK_TOOLS_PROMPT = (
    "You can use tools: web search (also reads a page when given its URL), Python, a terminal, file "
    "editing and any connected MCP tools. Use them whenever they make the result more accurate or "
    "complete, e.g. search instead of guessing current facts, run code instead of estimating. Your "
    "files live in a workspace shared with the other sub-tasks of the same coordinator; nothing outside "
    "it can be read or written, so do not try. There is no one to approve anything or answer questions."
)

TITLE_PREFIX = "↳ "


def sandbox_session_for(parent_thread_id: str, project_id: Optional[str]) -> str:
    """The coordinator chat's own tool workspace, as the chat page names it (sandbox-files.ts)."""
    return f"project-{project_id}" if project_id else parent_thread_id


def subtask_tool_fields(session_id: str) -> dict:
    """Every built-in tool plus MCP, no approval prompts, inside the OS sandbox (as Studio's own
    scheduled tasks run unattended). Deep research, browser and computer use need someone watching,
    so they stay off."""
    return {
        "enable_tools": True,
        "mcp_enabled": True,
        "permission_mode": "off",
        # With the X-Unsloth-Events header, "off" would still arm Studio's approval prompt for risky
        # calls; nobody is watching a sub-task, so opt out (same as a scheduled task, which has no header).
        "confirm_tool_calls": False,
        "run_tools_locally": True,
        "session_id": session_id,
    }


class StudioBridge(Protocol):
    def mint_key(self, tools: bool = False) -> tuple[str, Optional[int]]: ...
    def revoke_key(self, key_id: Optional[int]) -> None: ...
    def active_model(self, token: str) -> tuple[Optional[str], Optional[str]]: ...
    def thread_project(self, thread_id: str) -> tuple[bool, Optional[str]]: ...
    def create_chat(self, thread_id: str, title: str, model_id: str, gguf_variant: Optional[str],
                    project_id: Optional[str], created_at: int) -> None: ...
    def write_messages(self, thread_id: str, user_text: str, answer_text: str, reasoning: str,
                       model: str, started_at: int, finished_at: int, source: dict,
                       parts: Optional[list] = None) -> None: ...


@dataclass
class SubtaskSettings:
    default_max_tokens: int = 4096
    max_tokens_cap: int = 16384
    timeout_s: float = 1800.0
    queue_wait_s: float = 1800.0
    thinking: bool = True
    tools: bool = True


class SubtaskRunner:
    def __init__(
        self,
        store: SubtaskStore,
        bridge: StudioBridge,
        base_config: HelperConfig,
        settings: Optional[SubtaskSettings] = None,
        engine_factory: Optional[Callable[[HelperConfig, Callable[[], str], Callable[[], Optional[str]]], HelperEngine]] = None,
    ):
        self.store = store
        self.bridge = bridge
        self.base_config = base_config
        self.settings = settings or SubtaskSettings()
        self._engine_factory = engine_factory or (lambda cfg, tok, mod: HelperEngine(cfg, tok, mod))
        self._cancels: dict[str, threading.Event] = {}
        self._cancels_lock = threading.Lock()

    # ------------------------------------------------------------------ public

    def run(
        self,
        parent_thread_id: str,
        title: str,
        instructions: str,
        *,
        max_tokens: Optional[int] = None,
        thinking: Optional[bool] = None,
        cancel_event: Optional[threading.Event] = None,
        parent_cancel: Optional[threading.Event] = None,
        on_created: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        title = (title or "").strip()[:120] or "Sub-task"
        instructions = (instructions or "").strip()
        if not instructions:
            raise ValueError("A sub-task needs instructions.")
        exists, project_id = self.bridge.thread_project(parent_thread_id)
        if not exists:
            raise LookupError(f"Coordinator chat {parent_thread_id} does not exist.")

        record = self.store.create(parent_thread_id, title, instructions)
        sid = record["id"]
        cancel = cancel_event or threading.Event()
        with self._cancels_lock:
            self._cancels[sid] = cancel
        # Stopping the coordinator's reply stops its sub-task; stopping the sub-task (sidebar) must
        # NOT stop the coordinator, so the link only runs one way.
        finished_ev = threading.Event()
        if parent_cancel is not None:
            threading.Thread(
                target = _follow_cancel, args = (parent_cancel, cancel, finished_ev), daemon = True,
                name = f"subtask-cancel-{sid}",
            ).start()
        token, key_id = None, None
        try:
            token, key_id = self.bridge.mint_key(tools = self.settings.tools)
            model_id, variant = self.bridge.active_model(token)
            if not model_id:
                return self.store.update(sid, status = "failed", error = "No model is loaded in Studio.", finished_at = now_ms())

            child_id = str(uuid.uuid4())
            started = now_ms()
            self.bridge.create_chat(child_id, TITLE_PREFIX + title, model_id, variant, project_id, started)
            record = self.store.update(sid, child_thread_id = child_id, status = "running", model = model_id)
            if on_created:
                on_created(record)

            cfg = HelperConfig(
                base_url = self.base_config.base_url,
                default_max_tokens = self.settings.default_max_tokens,
                max_tokens_cap = self.settings.max_tokens_cap,
                timeout_s = self.settings.timeout_s,
                queue_wait_s = self.settings.queue_wait_s,
                connect_timeout_s = self.base_config.connect_timeout_s,
                log_dir = self.base_config.log_dir,
                system_prompt = SUBTASK_SYSTEM_PROMPT + ("\n\n" + SUBTASK_TOOLS_PROMPT if self.settings.tools else ""),
            )
            extra = subtask_tool_fields(sandbox_session_for(parent_thread_id, project_id)) if self.settings.tools else None
            engine = self._engine_factory(cfg, lambda: token, lambda: model_id)
            result: HelperResult = engine.run(
                instructions,
                max_tokens = max_tokens,
                thinking = self.settings.thinking if thinking is None else bool(thinking),
                cancel_event = cancel,
                request_extra = extra,
            )
            finished = max(now_ms(), started + 1)
            status = {"ok": "done", "truncated": "done", "error": "failed"}.get(result.status, result.status)
            answer = result.text if result.ok else f"_Sub-task {status}: {result.error or 'no result'}_"
            if result.status == "truncated":
                answer += "\n\n_(Stopped at the token budget.)_"
            parts = list(result.parts or [])
            if not result.ok or result.status == "truncated" or not parts:
                # Keep the tool calls that ran, then the status note / plain answer as the last part.
                parts = [p for p in parts if p.get("type") == "tool-call"] + [{"type": "text", "text": answer}]
            self.bridge.write_messages(
                child_id, instructions, answer, result.reasoning or "", result.model or model_id,
                started, finished, {"subtaskId": sid, "parentThreadId": parent_thread_id}, parts = parts,
            )
            return self.store.update(
                sid,
                status = status,
                result = result.text if result.ok else None,
                error = None if result.ok else result.error,
                prompt_tokens = result.prompt_tokens,
                completion_tokens = result.completion_tokens,
                elapsed_s = result.elapsed_s,
                transcript_path = result.transcript_path,
                tools_used = json.dumps(result.tools_used) if result.tools_used else None,
                finished_at = finished,
            )
        except Exception as exc:  # noqa: BLE001 - recorded, then re-raised for the caller
            self.store.update(sid, status = "failed", error = f"{type(exc).__name__}: {exc}", finished_at = now_ms())
            raise
        finally:
            finished_ev.set()
            with self._cancels_lock:
                self._cancels.pop(sid, None)
            if key_id is not None:
                self.bridge.revoke_key(key_id)

    def cancel(self, subtask_id: str) -> bool:
        with self._cancels_lock:
            ev = self._cancels.get(subtask_id)
        if ev is None:
            return False
        ev.set()
        return True

    def running_ids(self) -> list[str]:
        with self._cancels_lock:
            return list(self._cancels)


def _follow_cancel(parent: threading.Event, child: threading.Event, finished: threading.Event, poll_s: float = 0.25) -> None:
    """Any object with is_set() works as the parent (Studio passes a threading.Event)."""
    while True:
        if parent.is_set():
            child.set()
            return
        if finished.wait(poll_s):
            return
