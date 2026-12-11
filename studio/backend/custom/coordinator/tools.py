# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth.

"""Coordinator mode: a per-chat switch (off by default).

When a chat's switch is on, every reply in that chat is made by a coordinator:
  * it is offered ONLY the coordinator tools below (no web search, code, MCP, deep research...);
  * it gets a short system instruction telling it to plan, hand work to sub-tasks one at a time,
    read their results, check them and report;
  * each start_subtask call runs one sub-task as its own Studio chat, nested under this one in the
    sidebar, and waits for it.

Three hook lines in upstream files call in here (see custom/README.md):
  routes/inference.py  produce_openai_chat_completions -> prepare_chat_payload(payload)
  routes/inference.py  _select_request_tools           -> select_tools(payload, tools)
  core/inference/tools.py  execute_tool                -> execute(name, arguments, ...)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

from custom.coordinator import turns

logger = logging.getLogger(__name__)

START = "start_subtask"
LIST = "list_subtasks"
READ = "read_subtask"
REVIEW = "review_draft"
TOOL_NAMES = frozenset({START, LIST, READ, REVIEW})
BASE_TOOL_NAMES = frozenset({START, LIST, READ})

# Kept alongside ours: lets a long coordinator chat look back at its own trimmed turns.
_KEEP_UPSTREAM = frozenset({"search_conversation"})

RESULT_CHARS_INLINE = 6000
RESULT_CHARS_READ = 20000
USER_TEXT_CHARS = 200_000

COORDINATOR_PROMPT = """\
COORDINATOR MODE is on in this chat. You are the coordinator: you plan, delegate, check and report. \
You do not do the work yourself.

How to work:
1. Make a short plan: the sub-tasks needed, in order.
2. Start them one at a time with start_subtask. Sub-tasks can search the web, read web pages, run Python \
and a terminal, and create files in a workspace all sub-tasks of this chat share. A sub-task cannot see \
this chat or other sub-tasks' answers, so its instructions must be complete on their own: the goal, the exact material it \
needs (or include_user_message=true to pass the user's latest message word for word), earlier results it \
builds on, and what the result should look like.
3. Read each result and check it against the request. Fix small problems yourself in your final answer \
(drop or soften a wrong or doubtful claim). Redo a sub-task only when a required part is missing or wrong \
and you cannot fix it by editing: call start_subtask with corrects=<its id>, at most once per sub-task.
4. Finish with one reply that gives the combined result and says briefly what each sub-task did.

Rules: the user's own limits come first. If they say how many sub-tasks to use, or not to correct or redo \
anything, follow that exactly, even when a review reports problems; fix what you can in your final answer \
instead. Answer directly, without sub-tasks, only for questions about the plan or about results you already \
have. Never summarise or shorten the user's material unless they ask; pass it on in full. If the user \
stopped a sub-task, do not restart it unless they ask."""

RED_TEAM_COORDINATOR_PROMPT = """\
RED TEAM is on for this chat. A hidden red-teamer reviews every sub-task result before you see it; its \
verdict comes with the result.
- PASS, or PASS with minor notes: use the result. Handle notes in your final answer if they matter; never \
start a sub-task for them.
- MAJOR ISSUES: remove or correct the flagged claims yourself in your final answer. Redo the sub-task \
(start_subtask with corrects=<id>) only if a required part is missing or wrong and editing cannot fix it, \
and only if the user did not limit sub-tasks or corrections.
If you judge a finding wrong, say why in your final answer. Before your final answer, call review_draft \
once with your complete draft, fix what it finds, then give the final answer."""

REVIEW_TOOL = {
    "type": "function",
    "function": {
        "name": REVIEW,
        "description": "Have the red-teamer check your complete draft final answer against the user's request "
                       "before you give it. Returns PASS or a list of issues.",
        "parameters": {
            "type": "object",
            "properties": {"draft": {"type": "string", "description": "Your complete draft final answer."}},
            "required": ["draft"],
        },
    },
}

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": START,
            "description": (
                "Run one sub-task as its own chat (shown nested under this chat) and wait for its result. "
                "Sub-tasks run one at a time and see ONLY the instructions you give, so make them complete."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title for the sub-task chat, e.g. 'Draft the intro'."},
                    "instructions": {
                        "type": "string",
                        "description": "Complete, self-contained instructions, including any material and earlier results it needs.",
                    },
                    "include_user_message": {
                        "type": "boolean",
                        "description": "Append the user's latest message (with any attached document text) word for word, "
                        "so you don't have to copy it into the instructions.",
                    },
                    "corrects": {
                        "type": "string",
                        "description": "Only when redoing a sub-task: the id of the sub-task this one corrects. The earlier "
                        "result and its review are passed on, and only the flagged parts get changed. At most one "
                        "correction per sub-task.",
                    },
                },
                "required": ["title", "instructions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": LIST,
            "description": "List this chat's sub-tasks with their id, title and status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": READ,
            "description": "Read a sub-task's full result (long results come in parts; pass offset for the next part).",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Sub-task id from start_subtask or list_subtasks."},
                    "offset": {"type": "integer", "description": "Character offset to start from (default 0)."},
                },
                "required": ["id"],
            },
        },
    },
]

# The user's latest message per coordinator chat, captured when the request arrives, for
# include_user_message. Bounded: only the newest few chats are kept.
_last_user_text: dict[str, str] = {}
_last_user_lock = threading.Lock()
_LAST_USER_KEEP = 32


def _store():
    from custom import state  # noqa: PLC0415

    return state.store()


# ---------------------------------------------------------------------- request side


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n\n".join(parts)


def _prepend_system(payload, text: str) -> None:
    messages = payload.messages
    if messages and messages[0].role in ("system", "developer"):
        first = messages[0]
        if isinstance(first.content, str) or first.content is None:
            first.content = text + ("\n\n" + first.content if first.content else "")
            return
        for part in first.content:
            if getattr(part, "type", None) == "text" and isinstance(getattr(part, "text", None), str):
                part.text = text + "\n\n" + part.text
                return
    messages.insert(0, type(messages[0])(role = "system", content = text))


def _remember_user_text(thread_id: str, messages) -> None:
    """Keeps the user's latest message for include_user_message, and starts this turn's limits from it."""
    for m in reversed(messages):
        if m.role == "user":
            text = _text_of(m.content)[:USER_TEXT_CHARS]
            with _last_user_lock:
                _last_user_text.pop(thread_id, None)
                _last_user_text[thread_id] = text
                while len(_last_user_text) > _LAST_USER_KEEP:
                    _last_user_text.pop(next(iter(_last_user_text)))
            turns.begin(thread_id, text)
            return


def is_coordinator_request(payload, store = None) -> bool:
    thread_id = getattr(payload, "thread_id", None)
    if not thread_id:
        return False
    return (store or _store()).is_coordinator(thread_id)


def prepare_chat_payload(payload, store = None) -> bool:
    """Switches a coordinator chat's request to coordinator tools + instruction. Returns True if it did."""
    thread_id = getattr(payload, "thread_id", None)
    if not thread_id or not getattr(payload, "messages", None):
        return False
    st = store or _store()
    enabled = st.is_coordinator(thread_id)
    if not enabled:
        # A new chat's first message claims a switch flipped before the chat had an id.
        first_turn = not any(m.role == "assistant" for m in payload.messages)
        if not (first_turn and st.claim_arm(thread_id)):
            return False
    if getattr(payload, "provider_id", None) or getattr(payload, "provider_type", None):
        # External providers run their own tool loops; coordinator mode is for the local model.
        return False
    payload.enable_tools = True
    red = st.red_team_on(thread_id)
    payload.enabled_tools = sorted(TOOL_NAMES if red else BASE_TOOL_NAMES)
    payload.deep_research_armed = False
    payload.mcp_enabled = False
    _prepend_system(payload, COORDINATOR_PROMPT + ("\n\n" + RED_TEAM_COORDINATOR_PROMPT if red else ""))
    _remember_user_text(thread_id, payload.messages)
    return True


def select_tools(payload, tools: list[dict], store = None) -> list[dict]:
    """Coordinator chats get the coordinator tools only. Other chats: unchanged."""
    st = store or _store()
    if not is_coordinator_request(payload, st):
        return tools
    kept = [t for t in tools if t.get("function", {}).get("name") in _KEEP_UPSTREAM]
    red = [REVIEW_TOOL] if st.red_team_on(getattr(payload, "thread_id", None)) else []
    return list(TOOLS) + red + kept


# ---------------------------------------------------------------------- tool side


def _cap(text: str, limit: int, offset: int = 0) -> str:
    text = text or ""
    part = text[offset: offset + limit]
    end = offset + len(part)
    if end < len(text):
        part += f"\n\n[Showing characters {offset}-{end} of {len(text)}. Call read_subtask with offset={end} for more.]"
    return part


def tools_summary(tools_used) -> str:
    """'["web_search","web_search","python"]' -> 'web_search x2, python'."""
    import json  # noqa: PLC0415

    try:
        names = json.loads(tools_used) if isinstance(tools_used, str) else list(tools_used or [])
    except (TypeError, ValueError):
        return ""
    counts: dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    return ", ".join(f"{n} x{c}" if c > 1 else n for n, c in counts.items())


def _review_line(row: dict) -> str:
    from custom.coordinator.red_team import Review  # noqa: PLC0415

    return Review(row.get("review_status") or "error", row.get("review_text") or "").as_tool_text()


def _describe(row: dict) -> str:
    text = f"{row['id']} | {row['title']} | {row['status']}"
    if row.get("corrects_id"):
        text += f" | corrects {row['corrects_id']}"
    return text


CORRECTION_RESULT_CHARS = 20000


def correction_brief(instructions: str, earlier: dict) -> str:
    """What a correcting sub-task gets on top of the coordinator's instructions: the earlier result and
    its review, and the rule to change only what was flagged (rewrites made things worse in testing)."""
    result = (earlier.get("result") or "").strip()
    if len(result) > CORRECTION_RESULT_CHARS:
        result = result[:CORRECTION_RESULT_CHARS] + "\n[... cut]"
    text = instructions.rstrip() + "\n\n--- This is a correction of an earlier attempt ---\n"
    text += "The earlier result:\n<<<\n" + (result or "(none)") + "\n>>>\n"
    findings = (earlier.get("review_text") or "").strip()
    if findings:
        text += "A review found these problems:\n<<<\n" + findings + "\n>>>\n"
    text += (
        "Keep everything that was not flagged word for word. Change only the flagged parts: correct them if web "
        "search confirms the right fact, otherwise remove them. Do not add new facts, sources, citations, quotes "
        "or links."
    )
    return text


def execute(name: str, arguments: dict, *, thread_id: Optional[str] = None, **kwargs) -> str:
    """Runs one coordinator tool call and writes it to the coordinator audit log."""
    started = time.time()
    arguments = arguments if isinstance(arguments, dict) else {}
    result = _execute(name, arguments, thread_id = thread_id, **kwargs)
    turns.audit(thread_id or "", name, arguments, result, started)
    return result


def _execute(
    name: str,
    arguments: dict,
    *,
    cancel_event = None,
    thread_id: Optional[str] = None,
    store = None,
    runner_factory: Optional[Callable[[], Any]] = None,
    red_teamer_factory: Optional[Callable[[], Any]] = None,
    session_for: Optional[Callable[[str], str]] = None,
) -> str:
    st = store or _store()
    if not thread_id or not st.is_coordinator(thread_id):
        return f"Error: {name} only works in a chat with Coordinator mode switched on."

    def red_teamer():
        nonlocal red_teamer_factory
        if red_teamer_factory is None:
            from custom import state  # noqa: PLC0415

            red_teamer_factory = state.red_teamer
        return red_teamer_factory()

    def workspace() -> str:
        if session_for is not None:
            return session_for(thread_id)
        from custom import state  # noqa: PLC0415

        return state.workspace_for(thread_id)

    if name == REVIEW:
        if not st.red_team_on(thread_id):
            return "Red team is switched off for this chat; give your final answer."
        draft = str(arguments.get("draft") or "").strip()
        if not draft:
            return "Error: review_draft needs your complete draft answer."
        turn = turns.current(thread_id)
        if turn.draft_reviewed:
            return "Your draft was already reviewed for this message. Give your final answer now."
        turn.draft_reviewed = True
        with _last_user_lock:
            request = _last_user_text.get(thread_id, "")
        # The reviewer sees only the draft, so tell it what the coordinator did (e.g. "exactly one sub-task").
        request = (request + "\n\n" + turn.summary()).strip()
        review = red_teamer().review(request, draft, kind = "the user's request to the coordinator",
                                     session_id = workspace(), cancel_event = cancel_event)
        return review.as_tool_text() + (
            "\nFix the issues you agree with, then give your final answer." if review.status == "flagged" else
            "\nGive your final answer now." if review.status == "passed" else "")

    if name == LIST:
        rows = st.list_for_parent(thread_id)
        if not rows:
            return "No sub-tasks yet."
        return "id | title | status\n" + "\n".join(_describe(r) for r in rows)

    if name == READ:
        row = st.get(str(arguments.get("id") or ""))
        if row is None or row["parent_thread_id"] != thread_id:
            return "Error: no sub-task with that id in this chat. Use list_subtasks to see the ids."
        try:
            offset = max(0, int(arguments.get("offset") or 0))
        except (TypeError, ValueError):
            offset = 0
        if row["status"] != "done":
            return f"{_describe(row)}\n{row.get('error') or 'No result.'}"
        text = f"{_describe(row)}\n\n" + _cap(row.get("result") or "", RESULT_CHARS_READ, offset)
        if offset == 0 and row.get("review_status") in ("passed", "flagged"):
            text += "\n\n" + _review_line(row)
        return text

    if name == START:
        title = str(arguments.get("title") or "Sub-task")
        instructions = str(arguments.get("instructions") or "").strip()
        if arguments.get("include_user_message"):
            with _last_user_lock:
                user_text = _last_user_text.get(thread_id, "")
            if user_text:
                instructions += "\n\n--- The user's message, word for word ---\n" + user_text
        if not instructions:
            return "Error: start_subtask needs instructions."
        turn = turns.current(thread_id)
        earlier, root = None, None
        corrects = str(arguments.get("corrects") or "").strip()
        if corrects:
            earlier = st.get(corrects)
            if earlier is None or earlier["parent_thread_id"] != thread_id:
                return "Error: corrects must be the id of one of this chat's sub-tasks. Use list_subtasks to see the ids."
            root = earlier.get("corrects_id") or earlier["id"]
        refusal = turn.refuse_start(root)
        if refusal:
            return refusal
        brief = correction_brief(instructions, earlier) if earlier is not None else instructions
        if runner_factory is None:
            from custom import state  # noqa: PLC0415

            runner_factory = state.runner
        try:
            row = runner_factory().run(thread_id, title, brief, parent_cancel = cancel_event)
        except Exception as exc:  # noqa: BLE001 - the coordinator should see why, not crash the reply
            logger.exception("studio-custom: start_subtask failed")
            return f"Error: the sub-task could not run ({type(exc).__name__}: {exc})."
        turn.record_start(row["id"], row["title"], root)
        if root is not None:
            row = st.update(row["id"], corrects_id = root) or row
        head = f"Sub-task {row['id']} \"{row['title']}\": {row['status']}"
        if row.get("elapsed_s"):
            head += f" in {row['elapsed_s']:.0f}s"
        used = tools_summary(row.get("tools_used"))
        if used:
            head += f", tools used: {used}"
        if row["status"] == "done":
            text = head + ".\n\nResult:\n" + _cap(row.get("result") or "", RESULT_CHARS_INLINE).replace(
                "Call read_subtask with offset=", f"Call read_subtask with id={row['id']}, offset="
            )
            if st.red_team_on(thread_id) and not (cancel_event is not None and cancel_event.is_set()):
                st.update(row["id"], review_status = "reviewing")
                previous = (earlier or {}).get("review_text") if earlier is not None else None
                review = red_teamer().review(instructions, row.get("result") or "", kind = "a sub-task's instructions",
                                             session_id = workspace(), cancel_event = cancel_event,
                                             previous_findings = previous)
                st.update(row["id"], review_status = review.status, review_text = review.text or None)
                text += "\n\n" + review.as_tool_text()
            return text
        if row["status"] == "cancelled":
            if cancel_event is not None and cancel_event.is_set():
                return head + ". Your reply was stopped by the user."
            return head + ". The user stopped this sub-task. Do not restart it unless they ask."
        return head + f". {row.get('error') or 'No result.'}"

    return f"Error: unknown coordinator tool {name}."
