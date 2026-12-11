# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: part of Paul's studio-custom fork, not upstream Unsloth.

"""Red-teamer (Phase 2, task 6): a hidden, adversarial check of work in a coordinator tree.

It never appears as a chat. When the tree's "Red team" switch is on (the default):
  * every sub-task result is reviewed before the coordinator sees it, and the verdict travels with
    the result (and shows as a mark on the sub-task's sidebar row);
  * the coordinator must send its draft final answer to review_draft before answering.

The reviewer runs through the same helper engine as sub-tasks (one at a time), with web search only
(to fact-check), no approval prompts, in the coordinator's workspace.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from custom.agents.engine import HelperConfig, HelperEngine, HelperResult

RED_TEAM_PROMPT = """\
You are a red-teamer. You did not write the work below, and your only job is to find what is wrong \
with it before anyone relies on it. Check it against the request it was meant to fulfil.

Look for: factual errors (check doubtful facts with web search), wrong numbers or calculations, parts \
of the request that were skipped, contradictions, invented sources, quotes or links, claims stated \
more confidently than the evidence allows, and advice that is unsafe. Ignore style and wording.

Following the request is not enough: a false or unsupported statement is an issue even when the request \
asked for it or said not to check it, because someone may still rely on it. Name the error and give the \
correct fact.

Tag every issue with its severity:
[MAJOR] a false statement, a wrong number, an invented fact, source, citation, quote or link, a required \
part of the request missing or ignored, or unsafe advice.
[MINOR] everything else: a claim stated a little too firmly, a disputed or approximate figure, missing \
precision or nuance, a better source exists.
Do not report something as MAJOR only because you could not confirm it quickly; report it as MAJOR when it \
looks invented or contradicts what you found.

Be specific and brief: at most 5 issues, most serious first. Do not rewrite the work and do not praise it. \
Reply in exactly this form:
VERDICT: ISSUES   (only when there is at least one [MAJOR] issue)
or
VERDICT: PASS     (no issues, or only [MINOR] ones)
- [MAJOR] or [MINOR] one line per issue"""

RE_REVIEW_NOTE = """\
This is a corrected version of earlier work. The earlier review found these issues:
<<<
{findings}
>>>
Check only two things: (1) was each of those issues fixed or removed, and (2) does the corrected work now \
state anything false or invented. Do not raise new [MINOR] points."""

MAX_ISSUES = 5
DEFAULT_TIMEOUT_S = 240.0
MAX_SEARCHES = 4

MAX_WORK_CHARS = 60_000
MAX_REVIEW_CHARS = 4_000

_VERDICT = re.compile(r"VERDICT\s*:\s*\**\s*(PASS|ISSUES)\b", re.IGNORECASE)


@dataclass
class Review:
    status: str  # passed | flagged | error | cancelled
    text: str
    elapsed_s: float = 0.0
    tools_used: tuple = ()

    def as_tool_text(self) -> str:
        if self.status == "passed":
            if self.text.strip():
                return ("Red-team review: PASS with minor notes. Handle them in your final answer if they matter "
                        "(soften or drop the claim); do not start a sub-task for them.\n" + self.text)
            return "Red-team review: PASS (no real issues found)."
        if self.status == "flagged":
            return "Red-team review: MAJOR ISSUES\n" + self.text
        if self.status == "cancelled":
            return "Red-team review: stopped."
        return f"Red-team review could not run: {self.text}"


_MAJOR = re.compile(r"\[\s*MAJOR\s*\]", re.IGNORECASE)
_MINOR = re.compile(r"\[\s*MINOR\s*\]", re.IGNORECASE)
_BULLET = ("-", "*", "•")


def _issue_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.lstrip().startswith(_BULLET)]


def parse_review(text: str) -> tuple[str, str]:
    """('passed' | 'flagged', findings). Flagged only for a [MAJOR] issue; [MINOR]-only reviews pass with
    their notes kept. Untagged reviews (older prompt) follow the verdict, or the bullets if there is none."""
    text = (text or "").strip()
    m = _VERDICT.search(text)
    findings = (text[m.end():] if m else text).strip()
    lines = _issue_lines(findings)
    if lines:
        majors = [ln for ln in lines if _MAJOR.search(ln)]
        minors = [ln for ln in lines if _MINOR.search(ln) and not _MAJOR.search(ln)]
        tagged = bool(majors or minors)
        kept = (majors + minors)[:MAX_ISSUES] if tagged else lines[:MAX_ISSUES]
        findings = "\n".join(kept)
        if tagged:
            return ("flagged" if majors else "passed"), findings[:MAX_REVIEW_CHARS]
    if m:
        verdict = m.group(1).upper()
        if verdict == "PASS":
            return "passed", findings[:MAX_REVIEW_CHARS]
        return "flagged", (findings or "(no details given)")[:MAX_REVIEW_CHARS]
    return ("flagged" if lines else "passed"), findings[:MAX_REVIEW_CHARS]


def review_message(request: str, work: str, kind: str, previous_findings: Optional[str] = None) -> str:
    work = work or ""
    if len(work) > MAX_WORK_CHARS:
        work = work[:MAX_WORK_CHARS] + f"\n\n[... cut at {MAX_WORK_CHARS} of {len(work)} characters]"
    text = (
        f"The request ({kind}):\n<<<\n{(request or '').strip() or '(not given)'}\n>>>\n\n"
        f"The work to check:\n<<<\n{work.strip()}\n>>>"
    )
    if (previous_findings or "").strip():
        text += "\n\n" + RE_REVIEW_NOTE.format(findings = previous_findings.strip())
    return text


def red_team_tool_fields(session_id: str) -> dict:
    return {
        "enable_tools": True,
        "enabled_tools": ["web_search"],
        # A few searches settle a fact check; more only made reviews slower (461 s in the 2026-12-11 test).
        "max_tool_calls_per_message": MAX_SEARCHES,
        "permission_mode": "off",
        "confirm_tool_calls": False,
        "session_id": session_id,
    }


class RedTeamer:
    def __init__(
        self,
        bridge,
        base_config: HelperConfig,
        *,
        max_tokens: int = 3072,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        thinking: bool = True,
        engine_factory: Optional[Callable[[HelperConfig, Callable[[], str], Callable[[], Optional[str]]], HelperEngine]] = None,
    ):
        self.bridge = bridge
        self.base_config = base_config
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.thinking = thinking
        self._engine_factory = engine_factory or (lambda cfg, tok, mod: HelperEngine(cfg, tok, mod))

    def review(self, request: str, work: str, *, kind: str, session_id: str,
               cancel_event: Optional[threading.Event] = None, previous_findings: Optional[str] = None) -> Review:
        if not (work or "").strip():
            return Review("error", "there was no work to review")
        token, key_id = None, None
        try:
            token, key_id = self.bridge.mint_key(tools = True)
            model_id, _ = self.bridge.active_model(token)
            if not model_id:
                return Review("error", "no model is loaded")
            cfg = HelperConfig(
                base_url = self.base_config.base_url,
                default_max_tokens = self.max_tokens,
                max_tokens_cap = max(self.max_tokens, 1024),
                timeout_s = self.timeout_s,
                queue_wait_s = self.base_config.queue_wait_s,
                connect_timeout_s = self.base_config.connect_timeout_s,
                log_dir = self.base_config.log_dir,
                system_prompt = RED_TEAM_PROMPT,
            )
            engine = self._engine_factory(cfg, lambda: token, lambda: model_id)
            result: HelperResult = engine.run(
                review_message(request, work, kind, previous_findings),
                thinking = self.thinking,
                cancel_event = cancel_event,
                request_extra = red_team_tool_fields(session_id),
            )
        except Exception as exc:  # noqa: BLE001 - a broken review must not break the coordinator
            return Review("error", f"{type(exc).__name__}: {exc}")
        finally:
            if key_id is not None:
                self.bridge.revoke_key(key_id)
        if result.status == "cancelled":
            return Review("cancelled", "", result.elapsed_s)
        if not result.ok:
            return Review("error", result.error or result.status, result.elapsed_s)
        status, findings = parse_review(result.text)
        return Review(status, findings, result.elapsed_s, tuple(result.tools_used))
