# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth.

"""Per-turn limits for a coordinator chat, enforced in code rather than only asked for in the prompt.

A "turn" is one user message and everything the coordinator does to answer it. Each turn starts in
prepare_chat_payload (once per user message) and tracks:
  * the user's own limits, read from their message: "exactly one sub-task", "do not redo it";
  * how many sub-tasks ran, and how many corrections each sub-task got (default 1 allowed);
  * whether review_draft already ran (once per turn).

Added 2026-12-11 after a live test where "use exactly one sub-task" ran three (two red-team-driven
corrections, 22 minutes). Also writes an audit log of the coordinator's own tool calls.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

DEFAULT_MAX_CORRECTIONS = 1
DEFAULT_MAX_SUBTASKS_PER_TURN = 8
_KEEP_TURNS = 64

_NUMBERS = {
    "one": 1, "a single": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
# Needs a limiting word, so "start one sub-task for X and one for Y" is not read as a cap of one.
_LIMIT_RE = re.compile(
    r"\b(?:exactly|only|just|at\s+most|no\s+more\s+than|max(?:imum)?(?:\s+of)?)\s+"
    r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:separate\s+)?sub-?tasks?\b"
    r"|\b(a\s+single|single)\s+sub-?task\b",
    re.IGNORECASE,
)
_NO_CORRECTIONS_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|never)\s+(?:correct|redo|re-?run|retry|re-?do)\b"
    r"|\b(?:no|without)\s+(?:corrections?|redos?|re-?runs?|retries)\b",
    re.IGNORECASE,
)


def _env_int(name: str, default: int, low: int = 0) -> int:
    try:
        return max(low, int(os.environ.get(name, "").strip()))
    except ValueError:
        return default


def max_corrections() -> int:
    return _env_int("STUDIO_CUSTOM_MAX_CORRECTIONS", DEFAULT_MAX_CORRECTIONS)


def max_subtasks_per_turn() -> int:
    return _env_int("STUDIO_CUSTOM_MAX_SUBTASKS_PER_TURN", DEFAULT_MAX_SUBTASKS_PER_TURN, low = 1)


def user_limits(text: str) -> tuple[Optional[int], bool]:
    """(sub-task limit the user stated or None, whether they said not to correct/redo)."""
    text = text or ""
    limit = None
    for m in _LIMIT_RE.finditer(text):
        word = (m.group(1) or m.group(2) or "").lower()
        word = re.sub(r"\s+", " ", word)
        n = int(word) if word.isdigit() else _NUMBERS.get(word)
        if n:
            limit = n if limit is None else min(limit, n)
    return limit, bool(_NO_CORRECTIONS_RE.search(text))


@dataclass
class Turn:
    user_limit: Optional[int] = None
    no_corrections: bool = False
    max_corrections: int = DEFAULT_MAX_CORRECTIONS
    max_subtasks: int = DEFAULT_MAX_SUBTASKS_PER_TURN
    started: list = field(default_factory = list)  # [(id, title)]
    corrections: dict = field(default_factory = dict)  # root sub-task id -> corrections run
    draft_reviewed: bool = False
    started_at: float = field(default_factory = time.time)

    @property
    def subtask_cap(self) -> int:
        return min(self.user_limit, self.max_subtasks) if self.user_limit else self.max_subtasks

    def refuse_start(self, correcting_root: Optional[str]) -> Optional[str]:
        """Why another sub-task may not start now, or None when it may."""
        if self.user_limit is not None and len(self.started) >= self.user_limit:
            return (f"Not started: the user asked for {self.user_limit} sub-task"
                    f"{'' if self.user_limit == 1 else 's'} and {len(self.started)} already ran. Do not start more. "
                    "Fix any flagged problems yourself in your final answer (correct, soften or drop the claim) "
                    "and say what you changed.")
        if len(self.started) >= self.max_subtasks:
            return (f"Not started: {self.max_subtasks} sub-tasks already ran for this message, the limit per reply. "
                    "Give your final answer with what you have.")
        if correcting_root is not None:
            if self.no_corrections:
                return ("Not started: the user said not to correct or redo anything. Report the result as it is, "
                        "with the review's findings, in your final answer.")
            done = self.corrections.get(correcting_root, 0)
            if done >= self.max_corrections:
                return (f"Not started: sub-task {correcting_root} already had {done} correction"
                        f"{'' if done == 1 else 's'}, the limit. Fix the remaining problems yourself in your final "
                        "answer (correct, soften or drop the flagged claims).")
        return None

    def record_start(self, subtask_id: str, title: str, correcting_root: Optional[str]) -> None:
        self.started.append((subtask_id, title))
        if correcting_root is not None:
            self.corrections[correcting_root] = self.corrections.get(correcting_root, 0) + 1

    def summary(self) -> str:
        n = len(self.started)
        titles = ", ".join(f"'{t}'" for _, t in self.started) or "none"
        text = f"[The coordinator ran {n} sub-task{'' if n == 1 else 's'} for this request: {titles}.]"
        if self.user_limit is not None:
            text += f" [The user asked for {self.user_limit}.]"
        return text


_turns: dict[str, Turn] = {}
_lock = threading.Lock()


def begin(thread_id: str, user_text: str) -> Turn:
    limit, no_corr = user_limits(user_text)
    turn = Turn(user_limit = limit, no_corrections = no_corr, max_corrections = max_corrections(),
                max_subtasks = max_subtasks_per_turn())
    with _lock:
        _turns.pop(thread_id, None)
        _turns[thread_id] = turn
        while len(_turns) > _KEEP_TURNS:
            _turns.pop(next(iter(_turns)))
    return turn


def current(thread_id: str) -> Turn:
    """This chat's turn; a fresh one with default limits if none began (e.g. after a restart)."""
    with _lock:
        turn = _turns.get(thread_id)
        if turn is None:
            turn = _turns[thread_id] = Turn(max_corrections = max_corrections(), max_subtasks = max_subtasks_per_turn())
        return turn


# ---------------------------------------------------------------------- audit log


def _log_dir() -> Path:
    env = os.environ.get("STUDIO_CUSTOM_AGENT_LOG_DIR")
    return Path(env) if env else Path.home() / ".unsloth" / "studio" / "custom" / "agent-logs"


def audit(thread_id: str, tool: str, arguments: dict, result: str, started: float) -> None:
    """One JSON line per coordinator tool call: <log dir>/<day>/coordinator-<chat id>.jsonl. Never raises."""
    try:
        folder = _log_dir() / datetime.now().strftime("%Y-%m-%d")
        folder.mkdir(parents = True, exist_ok = True)
        args = {k: (v[:2000] + "…" if isinstance(v, str) and len(v) > 2000 else v) for k, v in (arguments or {}).items()}
        line = {
            "at": datetime.now().isoformat(timespec = "seconds"),
            "thread_id": thread_id,
            "tool": tool,
            "arguments": args,
            "seconds": round(time.time() - started, 1),
            "result_head": (result or "")[:1500],
        }
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", thread_id or "none")[:80]
        with open(folder / f"coordinator-{safe}.jsonl", "a", encoding = "utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii = False) + "\n")
    except Exception:  # noqa: BLE001
        pass
