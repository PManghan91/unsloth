# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth. See studio/backend/custom/README.md.

"""Helper engine: runs one throwaway "helper" chat against Studio's own OpenAI-compatible API.

A helper gets a fresh context (only the task and the context passed in), answers concisely, and
only its short final answer goes back to the caller. Guard rails:

* one helper at a time (a process-wide lock), so helpers never split the GPU or the context;
* a token budget (``max_tokens``, clamped to a configured cap);
* a wall-clock timeout;
* depth 1: helpers are sent no tools, and a request that is itself a helper call is refused;
* cancellation via a ``threading.Event`` checked while streaming;
* a full JSON transcript of every run.

The engine is transport-only: the endpoint and the bearer token come from callables, so the
Studio integration can mint short-lived internal keys (as Deep Research does) and tests can point
it at a fake server.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import httpx

__all__ = [
    "HELPER_HEADER",
    "HELPER_SYSTEM_PROMPT",
    "HelperConfig",
    "HelperEngine",
    "HelperResult",
    "HelperBusy",
    "HelperDepthExceeded",
]

# Sent on every helper request so Studio-side hooks can tell a helper call from a user chat.
HELPER_HEADER = "X-Studio-Custom-Helper"

HELPER_SYSTEM_PROMPT = (
    "You are a helper working for another assistant. You get one self-contained task. "
    "Do only that task, using only the context provided. Reply with the result itself: "
    "concise, complete, no preamble, no questions back. If the context is not enough to do "
    "the task, say exactly what is missing in one sentence."
)


class HelperBusy(RuntimeError):
    """Another helper is running and the queue wait ran out."""


class HelperDepthExceeded(RuntimeError):
    """A helper tried to start a helper."""


@dataclass
class HelperConfig:
    base_url: str = "http://127.0.0.1:8888"
    default_max_tokens: int = 1024
    max_tokens_cap: int = 4096
    timeout_s: float = 600.0
    queue_wait_s: float = 300.0
    connect_timeout_s: float = 10.0
    log_dir: Optional[Path] = None
    system_prompt: str = HELPER_SYSTEM_PROMPT

    @classmethod
    def from_env(cls) -> "HelperConfig":
        """Reads STUDIO_CUSTOM_AGENT_* overrides; anything unset keeps its default."""
        env = os.environ
        cfg = cls()
        cfg.base_url = env.get("STUDIO_CUSTOM_AGENT_BASE_URL", cfg.base_url).rstrip("/")
        for name, attr, cast in (
            ("STUDIO_CUSTOM_AGENT_DEFAULT_MAX_TOKENS", "default_max_tokens", int),
            ("STUDIO_CUSTOM_AGENT_MAX_TOKENS_CAP", "max_tokens_cap", int),
            ("STUDIO_CUSTOM_AGENT_TIMEOUT_S", "timeout_s", float),
            ("STUDIO_CUSTOM_AGENT_QUEUE_WAIT_S", "queue_wait_s", float),
        ):
            if env.get(name):
                setattr(cfg, attr, cast(env[name]))
        log_dir = env.get("STUDIO_CUSTOM_AGENT_LOG_DIR")
        cfg.log_dir = Path(log_dir) if log_dir else Path.home() / ".unsloth" / "studio" / "custom" / "agent-logs"
        return cfg


@dataclass
class HelperResult:
    run_id: str
    status: str  # "ok" | "cancelled" | "timeout" | "error" | "truncated"
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    model: Optional[str] = None
    error: Optional[str] = None
    transcript_path: Optional[str] = None
    reasoning: str = ""
    # With tools on: the answer as ordered parts (text / tool-call), and the tool names in call order.
    parts: list = field(default_factory = list)
    tools_used: list = field(default_factory = list)

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "truncated")

    def as_tool_text(self) -> str:
        """The short text handed back to the main chat."""
        tokens = f"{self.prompt_tokens}+{self.completion_tokens} tokens, {self.elapsed_s:.1f}s"
        if self.ok:
            note = " (stopped at the token budget)" if self.status == "truncated" else ""
            return f"{self.text.strip()}\n\n[helper {self.run_id}: {tokens}{note}]"
        return f"[helper {self.run_id} {self.status}: {self.error or 'no result'} ({tokens})]"


@dataclass
class _Transcript:
    run_id: str
    started: str
    task: str
    context: str
    request: dict
    status: str = "running"
    reasoning: str = ""
    answer: str = ""
    usage: dict = field(default_factory = dict)
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    finished: Optional[str] = None
    elapsed_s: float = 0.0
    parts: list = field(default_factory = list)
    tools_used: list = field(default_factory = list)
    _pending_text: str = ""

    def add_text(self, text: str) -> None:
        self.answer += text
        self._pending_text += text

    def flush_text(self) -> None:
        if self._pending_text:
            if self._pending_text.strip():
                self.parts.append({"type": "text", "text": self._pending_text})
            self._pending_text = ""

    def tool_event(self, event: dict) -> None:
        kind = event.get("type")
        call_id = str(event.get("tool_call_id") or "")
        name = event.get("tool_name") or ""
        existing = next((p for p in self.parts if p.get("type") == "tool-call" and p.get("toolCallId") == call_id), None)
        if kind == "tool_start":
            args = event.get("arguments") if isinstance(event.get("arguments"), dict) else {}
            args_text = event.get("arguments_text") or (json.dumps(args, ensure_ascii = False) if args else "")
            if existing is None:
                self.flush_text()
                self.parts.append({"type": "tool-call", "toolCallId": call_id or uuid.uuid4().hex, "toolName": name,
                                   "args": args, "argsText": args_text})
                self.tools_used.append(name)
            else:
                if args:
                    existing.update(args = args, argsText = args_text)
                if name:
                    existing["toolName"] = name
        elif kind == "tool_end" and existing is not None:
            result = event.get("result")
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii = False)
            existing["result"] = text[:TOOL_RESULT_KEEP_CHARS]

    def finish_parts(self) -> list:
        self.flush_text()
        texts = [p for p in self.parts if p.get("type") == "text"]
        if texts:
            texts[0]["text"] = texts[0]["text"].lstrip()
            texts[-1]["text"] = texts[-1]["text"].rstrip()
        return self.parts


# Tool results kept in the sub-task chat (the model saw the full result).
TOOL_RESULT_KEEP_CHARS = 50_000
_TOOL_EVENTS = ("tool_start", "tool_end")


# One helper at a time across the whole process.
_RUN_LOCK = threading.Lock()
# Marks threads that are currently running a helper (defence in depth for the depth-1 rule).
_IN_HELPER = threading.local()


def build_messages(task: str, context: str, system_prompt: str) -> list[dict]:
    user = task.strip()
    if context and context.strip():
        user = f"Task:\n{task.strip()}\n\nContext:\n{context.strip()}"
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def iter_sse_json(lines):
    """Yields parsed JSON objects from OpenAI-style SSE lines; stops at [DONE]."""
    for raw in lines:
        if not raw:
            continue
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


class HelperEngine:
    def __init__(
        self,
        config: HelperConfig,
        token_provider: Callable[[], str],
        model_provider: Optional[Callable[[], Optional[str]]] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.config = config
        self._token = token_provider
        self._model = model_provider
        self._transport = transport

    # ------------------------------------------------------------------ public

    def run(
        self,
        task: str,
        context: str = "",
        *,
        max_tokens: Optional[int] = None,
        thinking: bool = False,
        cancel_event: Optional[threading.Event] = None,
        is_helper_request: bool = False,
        system_prompt: Optional[str] = None,
        request_extra: Optional[dict] = None,
    ) -> HelperResult:
        """Runs one helper to completion (or cancel/timeout) and returns its short result.

        ``is_helper_request`` is True when the caller is itself a helper chat (the request carried
        HELPER_HEADER); helpers may not start helpers.
        """
        if not str(task or "").strip():
            raise ValueError("A helper needs a task.")
        if is_helper_request or getattr(_IN_HELPER, "active", False):
            raise HelperDepthExceeded("Helpers cannot start other helpers.")

        budget = self._clamp_tokens(max_tokens)
        if not _RUN_LOCK.acquire(timeout = max(0.0, self.config.queue_wait_s)):
            raise HelperBusy(f"Another helper is still running after {self.config.queue_wait_s:.0f}s.")
        _IN_HELPER.active = True
        try:
            return self._run_locked(task, context, budget, thinking, cancel_event, system_prompt or self.config.system_prompt,
                                    request_extra)
        finally:
            _IN_HELPER.active = False
            _RUN_LOCK.release()

    # ------------------------------------------------------------------ internals

    def _clamp_tokens(self, max_tokens: Optional[int]) -> int:
        value = self.config.default_max_tokens if not max_tokens else int(max_tokens)
        return max(16, min(value, self.config.max_tokens_cap))

    def _run_locked(self, task, context, budget, thinking, cancel_event, system_prompt, request_extra = None) -> HelperResult:
        run_id = uuid.uuid4().hex[:12]
        started = time.monotonic()
        model = self._model() if self._model else None
        payload = {
            "messages": build_messages(task, context, system_prompt),
            "max_tokens": budget,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        if model:
            payload["model"] = model
        if request_extra:
            # e.g. tools on for sub-tasks; the core fields above stay ours.
            payload.update({k: v for k, v in request_extra.items() if k not in payload})
        tr = _Transcript(
            run_id = run_id,
            started = datetime.now(timezone.utc).isoformat(),
            task = task,
            context = context,
            request = dict(payload),
        )
        result = HelperResult(run_id = run_id, status = "error", text = "", model = model)
        try:
            self._stream(payload, tr, started, cancel_event)
            if tr.status == "running":
                tr.status = "truncated" if tr.finish_reason == "length" else "ok"
            result.status = tr.status
            result.text = tr.answer.strip()
            result.reasoning = tr.reasoning
            result.parts = tr.finish_parts()
            result.tools_used = list(tr.tools_used)
            if result.ok and not result.text:
                result.status, tr.status = "error", "error"
                result.error = tr.error = "The helper returned an empty answer."
        except _Cancelled:
            result.parts, result.tools_used = tr.finish_parts(), list(tr.tools_used)
            result.status = tr.status = "cancelled"
            result.error = tr.error = "Cancelled."
        except _TimedOut:
            result.status = tr.status = "timeout"
            result.error = tr.error = f"No result within {self.config.timeout_s:.0f}s."
        except httpx.HTTPStatusError as exc:
            result.error = tr.error = f"Studio returned HTTP {exc.response.status_code}: {_short_body(exc.response)}"
            tr.status = "error"
        except (httpx.HTTPError, OSError, ValueError) as exc:
            result.error = tr.error = f"{type(exc).__name__}: {exc}"
            tr.status = "error"
        finally:
            elapsed = time.monotonic() - started
            result.elapsed_s = tr.elapsed_s = round(elapsed, 3)
            result.prompt_tokens = int(tr.usage.get("prompt_tokens") or 0)
            result.completion_tokens = int(tr.usage.get("completion_tokens") or 0)
            tr.finished = datetime.now(timezone.utc).isoformat()
            result.transcript_path = self._write_transcript(tr)
        return result

    def _stream(self, payload, tr: _Transcript, started: float, cancel_event) -> None:
        """Reads the stream on a worker thread so cancel and timeout act at once, even while a tool
        runs for minutes without sending a frame. Closing the response disconnects, and Studio stops
        a generation whose client has gone."""
        cfg = self.config
        deadline = started + cfg.timeout_s
        timeout = httpx.Timeout(cfg.timeout_s, connect = cfg.connect_timeout_s)
        if cancel_event is not None and cancel_event.is_set():
            raise _Cancelled()
        headers = {"Authorization": f"Bearer {self._token()}", HELPER_HEADER: "1", "X-Unsloth-Require-Text": "1"}
        if payload.get("enable_tools"):
            # Tool start/end frames, so the sub-task chat can show its tool calls.
            headers["X-Unsloth-Events"] = "1"
        done = threading.Event()
        abandon = threading.Event()
        box: dict = {}

        def read():
            _IN_HELPER.active = True  # the depth-1 rule holds on the reading thread too
            try:
                with httpx.Client(timeout = timeout, transport = self._transport, trust_env = False) as client:
                    with client.stream("POST", f"{cfg.base_url}/v1/chat/completions", json = payload, headers = headers) as resp:
                        box["resp"] = resp
                        if resp.status_code >= 400:
                            resp.read()
                            resp.raise_for_status()
                        for chunk in iter_sse_json(resp.iter_lines()):
                            if abandon.is_set():
                                return
                            self._apply_chunk(chunk, tr)
            except BaseException as exc:  # noqa: BLE001 - handed to the waiting thread
                box["error"] = exc
            finally:
                done.set()

        worker = threading.Thread(target = read, daemon = True, name = "helper-stream")
        worker.start()
        reason = None
        while not done.wait(0.2):
            if cancel_event is not None and cancel_event.is_set():
                reason = _Cancelled
            elif time.monotonic() > deadline:
                reason = _TimedOut
            if reason is not None:
                abandon.set()
                resp = box.get("resp")
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:  # noqa: BLE001
                        pass
                raise reason()
        if cancel_event is not None and cancel_event.is_set():
            raise _Cancelled()
        if "error" in box:
            raise box["error"]

    @staticmethod
    def _apply_chunk(chunk: dict, tr: _Transcript) -> None:
        if chunk.get("type") in _TOOL_EVENTS:
            tr.tool_event(chunk)
            return
        if chunk.get("usage"):
            tr.usage = chunk["usage"]
        if chunk.get("error"):
            raise ValueError(str(chunk["error"].get("message") if isinstance(chunk["error"], dict) else chunk["error"]))
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                tr.reasoning += delta["reasoning_content"]
            if delta.get("content"):
                tr.add_text(delta["content"])
            if choice.get("finish_reason"):
                tr.finish_reason = choice["finish_reason"]

    def _write_transcript(self, tr: _Transcript) -> Optional[str]:
        if not self.config.log_dir:
            return None
        try:
            day = datetime.now().strftime("%Y-%m-%d")
            folder = Path(self.config.log_dir) / day
            folder.mkdir(parents = True, exist_ok = True)
            path = folder / f"{datetime.now().strftime('%H%M%S')}_{tr.run_id}.json"
            path.write_text(json.dumps(asdict(tr), indent = 2, ensure_ascii = False), encoding = "utf-8")
            return str(path)
        except OSError:
            return None


class _Cancelled(Exception):
    pass


class _TimedOut(Exception):
    pass


def _short_body(resp: httpx.Response, limit: int = 300) -> str:
    try:
        text = resp.text
    except Exception:
        return ""
    return text[:limit].replace("\n", " ")
