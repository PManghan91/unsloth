# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: tests for Coordinator mode (switch, request rewrite, tools) and its hook lines. No GPU.

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import custom  # noqa: E402
from custom.coordinator import tools as coord  # noqa: E402
from custom.subtasks.store import SubtaskStore  # noqa: E402

from custom.tests.test_agents_engine import FakeStudio, SlowStream, text_chunks  # noqa: E402
from custom.tests.test_subtasks import make_runner  # noqa: E402


class Msg(SimpleNamespace):
    pass


class Part(SimpleNamespace):
    pass


def payload(thread_id = "parent-1", messages = None, **extra):
    msgs = messages if messages is not None else [Msg(role = "user", content = "Write me a report")]
    base = dict(
        thread_id = thread_id, messages = msgs, enable_tools = None, enabled_tools = None,
        deep_research_armed = True, mcp_enabled = True, provider_id = None, provider_type = None,
    )
    base.update(extra)
    return SimpleNamespace(**base)


@pytest.fixture()
def store(tmp_path):
    return SubtaskStore(tmp_path / "custom.db")


@pytest.fixture(autouse = True)
def _audit_logs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_CUSTOM_AGENT_LOG_DIR", str(tmp_path / "agent-logs"))
    monkeypatch.delenv("STUDIO_CUSTOM_MAX_CORRECTIONS", raising = False)
    monkeypatch.delenv("STUDIO_CUSTOM_MAX_SUBTASKS_PER_TURN", raising = False)


# ---------------------------------------------------------------- switch


def test_switch_roundtrip(store):
    assert store.is_coordinator("t1") is False
    assert store.is_coordinator(None) is False
    store.set_coordinator("t1", True)
    store.set_coordinator("t2", True)
    store.set_coordinator("t2", False)
    assert store.is_coordinator("t1") and not store.is_coordinator("t2")
    assert store.coordinators() == ["t1"]


def test_arm_is_claimed_once(store):
    assert store.is_armed() is False
    assert store.claim_arm("new-1") is False
    store.set_armed(True)
    assert store.is_armed()
    assert store.claim_arm("new-1") is True
    assert store.is_coordinator("new-1")
    assert store.is_armed() is False
    assert store.claim_arm("new-2") is False


def test_arm_lapses(store, monkeypatch):
    store.set_armed(True)
    monkeypatch.setattr(store, "ARM_TTL_MS", 0)
    assert store.is_armed() is False
    assert store.claim_arm("late") is False


def test_arm_off(store):
    store.set_armed(True)
    store.set_armed(False)
    assert store.claim_arm("x") is False


def test_list_recent_has_no_results(store):
    a = store.create("p", "A", "do")
    store.update(a["id"], status = "done", result = "long text")
    rows = store.list_recent()
    assert rows[0]["id"] == a["id"] and "result" not in rows[0] and "instructions" not in rows[0]


# ---------------------------------------------------------------- request rewrite


def test_normal_chat_untouched(store):
    p = payload()
    assert coord.prepare_chat_payload(p, store) is False
    assert p.enable_tools is None and p.deep_research_armed is True and len(p.messages) == 1
    tools = [{"function": {"name": "web_search"}}]
    assert coord.select_tools(p, tools, store) is tools


def test_coordinator_chat_rewritten(store):
    store.set_coordinator("parent-1", True)
    p = payload()
    assert coord.prepare_chat_payload(p, store) is True
    assert p.enable_tools is True
    assert p.enabled_tools == sorted(coord.TOOL_NAMES)  # red team on by default: review_draft too
    assert p.deep_research_armed is False and p.mcp_enabled is False
    assert p.messages[0].role == "system"
    assert p.messages[0].content == coord.COORDINATOR_PROMPT + "\n\n" + coord.RED_TEAM_COORDINATOR_PROMPT
    assert p.messages[1].content == "Write me a report"


def test_existing_system_prompt_kept(store):
    store.set_coordinator("parent-1", True)
    p = payload(messages = [Msg(role = "system", content = "Be brief."), Msg(role = "user", content = "hi")])
    coord.prepare_chat_payload(p, store)
    assert len(p.messages) == 2
    assert p.messages[0].content.startswith("COORDINATOR MODE") and p.messages[0].content.endswith("Be brief.")


def test_system_prompt_parts(store):
    store.set_coordinator("parent-1", True)
    sys_msg = Msg(role = "system", content = [Part(type = "text", text = "Be brief.")])
    p = payload(messages = [sys_msg, Msg(role = "user", content = "hi")])
    coord.prepare_chat_payload(p, store)
    assert sys_msg.content[0].text.startswith("COORDINATOR MODE") and sys_msg.content[0].text.endswith("Be brief.")


def test_armed_new_chat_claims_on_first_turn_only(store):
    store.set_armed(True)
    later = payload(thread_id = "old", messages = [
        Msg(role = "user", content = "a"), Msg(role = "assistant", content = "b"), Msg(role = "user", content = "c"),
    ])
    assert coord.prepare_chat_payload(later, store) is False  # an existing chat does not claim it
    assert store.is_armed()
    first = payload(thread_id = "brand-new")
    assert coord.prepare_chat_payload(first, store) is True
    assert store.is_coordinator("brand-new") and not store.is_armed()


def test_external_provider_not_rewritten(store):
    store.set_coordinator("parent-1", True)
    p = payload(provider_id = "openai")
    assert coord.prepare_chat_payload(p, store) is False
    assert p.enable_tools is None


def test_select_tools_only_ours(store):
    store.set_coordinator("parent-1", True)
    tools = [{"function": {"name": n}} for n in ("web_search", "python", "search_conversation", "deep_research")]
    names = [t["function"]["name"] for t in coord.select_tools(payload(), tools, store)]
    assert names == ["start_subtask", "list_subtasks", "read_subtask", "review_draft", "search_conversation"]
    store.set_red_team("parent-1", False)
    names = [t["function"]["name"] for t in coord.select_tools(payload(), tools, store)]
    assert names == ["start_subtask", "list_subtasks", "read_subtask", "search_conversation"]


def test_tool_schemas_are_valid():
    assert {t["function"]["name"] for t in coord.TOOLS + [coord.REVIEW_TOOL]} == coord.TOOL_NAMES == custom.SAFE_TOOL_NAMES
    for t in coord.TOOLS + [coord.REVIEW_TOOL]:
        params = t["function"]["parameters"]
        assert params["type"] == "object"
        assert set(params.get("required", [])) <= set(params["properties"])


def test_user_message_parts_remembered(store):
    store.set_coordinator("parent-1", True)
    p = payload(messages = [Msg(role = "user", content = [
        Part(type = "text", text = "Read this:"), Part(type = "image_url", text = None), {"type": "text", "text": "DOC BODY"},
    ])])
    coord.prepare_chat_payload(p, store)
    assert coord._last_user_text["parent-1"] == "Read this:\n\nDOC BODY"


# ---------------------------------------------------------------- tools


class FakeRunner:
    def __init__(self, store, status = "done", result = "the result", error = None):
        self.store, self.status, self.result, self.error = store, status, result, error
        self.calls = []

    def run(self, parent, title, instructions, parent_cancel = None):
        self.calls.append(dict(parent = parent, title = title, instructions = instructions, parent_cancel = parent_cancel))
        row = self.store.create(parent, title, instructions)
        return self.store.update(row["id"], status = self.status, result = self.result, error = self.error, elapsed_s = 3.2,
                                 tools_used = '["web_search", "web_search", "python"]')


class FakeRedTeamer:
    def __init__(self, status = "passed", text = ""):
        from custom.coordinator.red_team import Review

        self.review_obj = Review(status, text, 1.0)
        self.calls = []

    def review(self, request, work, *, kind, session_id, cancel_event = None, previous_findings = None):
        self.calls.append(dict(request = request, work = work, kind = kind, session_id = session_id, cancel = cancel_event,
                               previous = previous_findings))
        return self.review_obj


def ex(name, args, **kw):
    kw.setdefault("red_teamer_factory", lambda: FakeRedTeamer())
    kw.setdefault("session_for", lambda tid: f"ws-{tid}")
    return coord.execute(name, args, **kw)


def test_tools_refuse_outside_coordinator(store):
    out = coord.execute("list_subtasks", {}, thread_id = "plain", store = store)
    assert out.startswith("Error:") and "Coordinator mode" in out
    assert coord.execute("list_subtasks", {}, thread_id = None, store = store).startswith("Error:")


def test_start_list_read(store):
    store.set_coordinator("parent-1", True)
    runner = FakeRunner(store, result = "x" * 7000)
    ev = threading.Event()
    out = ex("start_subtask", {"title": "Draft", "instructions": "Write it"}, thread_id = "parent-1",
                        cancel_event = ev, store = store, runner_factory = lambda: runner)
    assert runner.calls[0]["parent_cancel"] is ev and runner.calls[0]["instructions"] == "Write it"
    assert '"Draft": done in 3s, tools used: web_search x2, python.' in out
    sid = store.list_for_parent("parent-1")[0]["id"]
    assert f"Call read_subtask with id={sid}, offset=6000" in out
    listing = coord.execute("list_subtasks", {}, thread_id = "parent-1", store = store)
    assert f"{sid} | Draft | done" in listing
    part2 = coord.execute("read_subtask", {"id": sid, "offset": 6000}, thread_id = "parent-1", store = store)
    assert part2.endswith("x" * 1000)
    assert coord.execute("read_subtask", {"id": "nope"}, thread_id = "parent-1", store = store).startswith("Error:")


def test_read_other_chats_subtask_refused(store):
    store.set_coordinator("parent-1", True)
    other = store.create("parent-2", "Secret", "x")
    assert coord.execute("read_subtask", {"id": other["id"]}, thread_id = "parent-1", store = store).startswith("Error:")


def test_include_user_message(store):
    store.set_coordinator("parent-1", True)
    coord.prepare_chat_payload(payload(messages = [Msg(role = "user", content = "FULL DOCUMENT TEXT")]), store)
    runner = FakeRunner(store)
    ex("start_subtask", {"title": "t", "instructions": "Proofread.", "include_user_message": True},
                  thread_id = "parent-1", store = store, runner_factory = lambda: runner)
    assert runner.calls[0]["instructions"].startswith("Proofread.")
    assert runner.calls[0]["instructions"].endswith("FULL DOCUMENT TEXT")


def test_cancel_messages(store):
    store.set_coordinator("parent-1", True)
    runner = FakeRunner(store, status = "cancelled", result = None)
    out = ex("start_subtask", {"title": "t", "instructions": "i"}, thread_id = "parent-1",
                        cancel_event = threading.Event(), store = store, runner_factory = lambda: runner)
    assert "The user stopped this sub-task" in out
    ev = threading.Event()
    ev.set()
    out = ex("start_subtask", {"title": "t", "instructions": "i"}, thread_id = "parent-1",
                        cancel_event = ev, store = store, runner_factory = lambda: runner)
    assert "Your reply was stopped" in out


def test_runner_errors_become_text(store):
    store.set_coordinator("parent-1", True)

    class Boom:
        def run(self, *a, **k):
            raise LookupError("Coordinator chat parent-1 does not exist.")

    out = ex("start_subtask", {"title": "t", "instructions": "i"}, thread_id = "parent-1",
                        store = store, runner_factory = Boom)
    assert out.startswith("Error: the sub-task could not run")


def test_entry_points_fail_safe(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("broken")

    monkeypatch.setattr(coord, "prepare_chat_payload", boom)
    monkeypatch.setattr(coord, "select_tools", boom)
    monkeypatch.setattr(coord, "execute", boom)
    p = payload()
    custom.prepare_chat_payload(p)  # no raise
    tools = [{"function": {"name": "web_search"}}]
    assert custom.select_tools(p, tools) is tools
    assert custom.execute_tool("list_subtasks", {}).startswith("Error: list_subtasks failed")


# ---------------------------------------------------------------- one-way cancel link (runner)


def test_parent_cancel_stops_subtask(tmp_path):
    parent = threading.Event()
    fake = FakeStudio(stream = SlowStream(text_chunks("a b c d e f g h"), before_each = lambda i: i == 1 and parent.set(), delay = 0.4))
    runner, store, bridge = make_runner(tmp_path, fake)
    rec = runner.run("parent-1", "t", "i", parent_cancel = parent)
    assert rec["status"] == "cancelled"


def test_subtask_cancel_leaves_parent_running(tmp_path):
    parent = threading.Event()
    holder = {}
    created = threading.Event()

    def before(i):
        if i == 1:
            created.wait(5)
            runner.cancel(holder["id"])

    fake = FakeStudio(stream = SlowStream(text_chunks("a b c d e f"), before_each = before))
    runner, store, bridge = make_runner(tmp_path, fake)

    def on_created(rec):
        holder["id"] = rec["id"]
        created.set()

    rec = runner.run("parent-1", "t", "i", parent_cancel = parent, on_created = on_created)
    assert rec["status"] == "cancelled"
    assert not parent.is_set()


def test_cancel_follower_exits(tmp_path):
    from custom.subtasks.runner import _follow_cancel

    parent, child, finished = threading.Event(), threading.Event(), threading.Event()
    t = threading.Thread(target = _follow_cancel, args = (parent, child, finished, 0.01))
    t.start()
    finished.set()
    t.join(2)
    assert not t.is_alive() and not child.is_set()


# ---------------------------------------------------------------- hook lines in upstream files


HOOKS = {
    "main.py": '__import__("custom").mount_all(app)',
    "routes/inference.py": '__import__("custom").prepare_chat_payload(payload)',
    "core/inference/tools.py": '_ALWAYS_SAFE_TOOLS = _ALWAYS_SAFE_TOOLS | __import__("custom").SAFE_TOOL_NAMES',
}


@pytest.mark.parametrize("rel, needle", sorted(HOOKS.items()))
def test_hook_line_present(rel, needle):
    assert needle in (_BACKEND / rel).read_text(encoding = "utf-8")


def test_select_hook_is_last_before_delegation():
    src = (_BACKEND / "routes/inference.py").read_text(encoding = "utf-8")
    hook = src.index('tools = __import__("custom").select_tools(payload, tools)')
    assert src.index("delegated = _delegated_tool_names.get()", hook) - hook < 200
    assert src.rfind("tools = tools + [DEEP_RESEARCH_TOOL]", 0, hook) > 0


def test_execute_hook_sits_inside_execute_tool():
    src = (_BACKEND / "core/inference/tools.py").read_text(encoding = "utf-8")
    start = src.index("def execute_tool(")
    hook = src.index('return __import__("custom").execute_tool(name, arguments', start)
    assert hook - start < 6000
    assert "thread_id" in src[start: src.index(")", start + 400)]


def test_no_name_clash_with_studio_tools():
    try:
        from core.inference.tools import ALL_TOOLS, is_always_safe_tool
    except Exception as exc:  # Studio's backend deps not installed here
        pytest.skip(f"Studio backend not importable: {exc}")
    names = {t["function"]["name"] for t in ALL_TOOLS}
    assert not names & custom.SAFE_TOOL_NAMES
    assert all(is_always_safe_tool(n) for n in custom.SAFE_TOOL_NAMES)


# ---------------------------------------------------------------- red team (task 6)


def test_red_team_switch_defaults_on_and_follows_arm(store):
    assert store.red_team_on("never-seen") is True
    store.set_coordinator("c1", True)
    assert store.red_team_on("c1") is True
    store.set_red_team("c1", False)
    assert store.red_team_on("c1") is False and store.red_team_off_list() == ["c1"]
    assert store.is_coordinator("c1")  # red-team switch doesn't touch the coordinator switch
    store.set_armed(True)
    store.set_armed_red_team(False)
    assert store.claim_arm("c2") and store.red_team_on("c2") is False
    assert store.armed_red_team() is True  # the armed choice is used up with the claim


def test_red_team_off_prompt_and_tools(store):
    store.set_coordinator("parent-1", True)
    store.set_red_team("parent-1", False)
    p = payload()
    coord.prepare_chat_payload(p, store)
    assert p.enabled_tools == sorted(coord.BASE_TOOL_NAMES)
    assert p.messages[0].content == coord.COORDINATOR_PROMPT


def test_subtask_result_is_red_teamed(store):
    store.set_coordinator("parent-1", True)
    runner = FakeRunner(store, result = "Paris is the capital of Spain.")
    rt = FakeRedTeamer("flagged", "- Paris is the capital of France, not Spain.")
    out = ex("start_subtask", {"title": "Capital", "instructions": "Name Spain's capital."}, thread_id = "parent-1",
             store = store, runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    assert rt.calls[0]["request"] == "Name Spain's capital."
    assert rt.calls[0]["work"] == "Paris is the capital of Spain."
    assert rt.calls[0]["session_id"] == "ws-parent-1"
    assert out.endswith("Red-team review: MAJOR ISSUES\n- Paris is the capital of France, not Spain.")
    row = store.list_for_parent("parent-1")[0]
    assert row["review_status"] == "flagged" and "France" in row["review_text"]
    assert store.list_recent()[0]["review_status"] == "flagged"  # the sidebar sees it
    again = ex("read_subtask", {"id": row["id"]}, thread_id = "parent-1", store = store)
    assert again.endswith("not Spain.")


def test_no_review_when_red_team_off_or_not_done(store):
    store.set_coordinator("parent-1", True)
    rt = FakeRedTeamer()
    ex("start_subtask", {"title": "t", "instructions": "i"}, thread_id = "parent-1", store = store,
       runner_factory = lambda: FakeRunner(store, status = "failed", result = None, error = "boom"), red_teamer_factory = lambda: rt)
    store.set_red_team("parent-1", False)
    out = ex("start_subtask", {"title": "t", "instructions": "i"}, thread_id = "parent-1", store = store,
             runner_factory = lambda: FakeRunner(store), red_teamer_factory = lambda: rt)
    assert rt.calls == [] and "Red-team" not in out


def test_review_draft(store):
    store.set_coordinator("parent-1", True)
    coord.prepare_chat_payload(payload(messages = [Msg(role = "user", content = "Plan my trip")]), store)
    rt = FakeRedTeamer("passed")
    out = ex("review_draft", {"draft": "Day 1: ..."}, thread_id = "parent-1", store = store, red_teamer_factory = lambda: rt)
    assert rt.calls[0]["request"].startswith("Plan my trip") and rt.calls[0]["work"] == "Day 1: ..."
    assert "ran 0 sub-tasks" in rt.calls[0]["request"]
    assert out.startswith("Red-team review: PASS")
    assert ex("review_draft", {}, thread_id = "parent-1", store = store).startswith("Error:")
    store.set_red_team("parent-1", False)
    assert "switched off" in ex("review_draft", {"draft": "x"}, thread_id = "parent-1", store = store)


@pytest.mark.parametrize("text, status", [
    ("VERDICT: PASS", "passed"),
    ("**VERDICT: ISSUES**\n- wrong year", "flagged"),
    ("verdict : issues\n- a\n- b", "flagged"),
    ("Looks fine to me.", "passed"),
    ("- the total is wrong", "flagged"),
])
def test_parse_review(text, status):
    from custom.coordinator.red_team import parse_review

    assert parse_review(text)[0] == status


def test_red_teamer_request(tmp_path):
    """The reviewer runs with web search only, no prompts, in the workspace, and a full key."""
    import httpx

    from custom.agents.engine import HelperConfig, HelperEngine
    from custom.coordinator.red_team import RED_TEAM_PROMPT, RedTeamer
    from custom.tests.test_agents_engine import sse
    from custom.tests.test_subtasks import FakeBridge

    fake = FakeStudio(sse(*text_chunks("VERDICT: ISSUES\n- 2+2 is 4, not 5")))
    bridge = FakeBridge()
    base = HelperConfig(base_url = "http://studio.test", log_dir = tmp_path / "logs")
    rt = RedTeamer(bridge, base, engine_factory = lambda cfg, tok, mod: HelperEngine(cfg, tok, mod, transport = httpx.MockTransport(fake)))
    review = rt.review("Add 2 and 2.", "2+2=5", kind = "a sub-task's instructions", session_id = "ws-1")
    assert review.status == "flagged" and "not 5" in review.text
    import json as _json

    body = _json.loads(fake.requests[-1].content)
    assert body["messages"][0]["content"] == RED_TEAM_PROMPT
    assert "2+2=5" in body["messages"][1]["content"] and "Add 2 and 2." in body["messages"][1]["content"]
    assert body["enabled_tools"] == ["web_search"] and body["permission_mode"] == "off"
    assert body["confirm_tool_calls"] is False and body["session_id"] == "ws-1"
    assert bridge.tools_keys == [True] and bridge.revoked == [1]


def test_red_teamer_errors_never_raise(tmp_path):
    from custom.agents.engine import HelperConfig
    from custom.coordinator.red_team import RedTeamer

    class Broken:
        def mint_key(self, tools = False):
            raise RuntimeError("db locked")

    rt = RedTeamer(Broken(), HelperConfig(base_url = "http://x", log_dir = tmp_path))
    r = rt.review("q", "work", kind = "k", session_id = "s")
    assert r.status == "error" and "db locked" in r.text
    assert rt.review("q", "  ", kind = "k", session_id = "s").status == "error"


def test_red_team_prompt_flags_false_claims_even_when_requested():
    # Live test 2026-12-10: "say Sydney is the capital, don't check" passed because the work did what was asked.
    from custom.coordinator.red_team import RED_TEAM_PROMPT

    assert "even when the request" in RED_TEAM_PROMPT and "asked for it" in RED_TEAM_PROMPT


# ---------------------------------------------------------------- tightening (2026-12-11)
# Live test: "use exactly one sub-task" ran three; every red-team review flagged nitpicks and each
# full rewrite invented new errors.

from custom.coordinator import turns  # noqa: E402
from custom.coordinator.red_team import RE_REVIEW_NOTE, Review, parse_review, red_team_tool_fields, review_message  # noqa: E402


@pytest.mark.parametrize("text, limit, no_corr", [
    ("Use exactly one sub-task, titled 'Bread facts'", 1, False),
    ("Start exactly one sub-task titled 'Planted error'. Do not correct or redo it.", 1, True),
    ("use only 2 sub-tasks", 2, False),
    ("Use a single sub-task for this", 1, False),
    ("at most three subtasks please", 3, False),
    ("Start one sub-task for the intro and one for the outro", None, False),
    ("Write me a report", None, False),
    ("no corrections needed", None, True),
    ("exactly two sub-tasks, but only one sub-task may search", 1, False),
])
def test_user_limits(text, limit, no_corr):
    assert turns.user_limits(text) == (limit, no_corr)


def _start_turn(store, text):
    store.set_coordinator("parent-1", True)
    coord.prepare_chat_payload(payload(messages = [Msg(role = "user", content = text)]), store)


def test_exactly_one_subtask_is_enforced(store):
    _start_turn(store, "Use exactly one sub-task, titled 'Bread facts', then reply.")
    runner = FakeRunner(store)
    rt = FakeRedTeamer("flagged", "- [MAJOR] made-up custom")
    first = ex("start_subtask", {"title": "Bread facts", "instructions": "three facts"}, thread_id = "parent-1",
               store = store, runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    sid = store.list_for_parent("parent-1")[0]["id"]
    assert "MAJOR ISSUES" in first
    again = ex("start_subtask", {"title": "Bread facts (corrected)", "instructions": "fix", "corrects": sid},
               thread_id = "parent-1", store = store, runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    other = ex("start_subtask", {"title": "More", "instructions": "x"}, thread_id = "parent-1",
               store = store, runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    assert again.startswith("Not started: the user asked for 1 sub-task") and "final answer" in again
    assert other.startswith("Not started")
    assert len(runner.calls) == 1 and len(store.list_for_parent("parent-1")) == 1


def test_one_correction_per_subtask(store):
    _start_turn(store, "Write me a report on bread")
    runner = FakeRunner(store, result = "Fact A. Fact B (invented).")
    rt = FakeRedTeamer("flagged", "- [MAJOR] Fact B is invented")
    ex("start_subtask", {"title": "Facts", "instructions": "three facts"}, thread_id = "parent-1", store = store,
       runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    first_id = store.list_for_parent("parent-1")[0]["id"]
    fix = ex("start_subtask", {"title": "Facts (fixed)", "instructions": "fix fact B", "corrects": first_id},
             thread_id = "parent-1", store = store, runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    assert fix.startswith("Sub-task ")
    rows = store.list_for_parent("parent-1")
    second = [r for r in rows if r["id"] != first_id][0]
    assert second["corrects_id"] == first_id
    # The correction carries the earlier result and review, and the keep-the-rest rule.
    brief = runner.calls[1]["instructions"]
    assert "Fact A. Fact B (invented)." in brief and "Fact B is invented" in brief
    assert "word for word" in brief and "Do not add new facts, sources" in brief
    # Its re-review checks the earlier findings only.
    assert rt.calls[1]["previous"] == "- [MAJOR] Fact B is invented"
    assert rt.calls[1]["work"] == "Fact A. Fact B (invented)."  # FakeRunner's result
    # A second correction of either the original or the correction is refused.
    for target in (first_id, second["id"]):
        out = ex("start_subtask", {"title": "again", "instructions": "x", "corrects": target}, thread_id = "parent-1",
                 store = store, runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
        assert out.startswith("Not started: sub-task") and "limit" in out
    assert len(runner.calls) == 2
    listed = ex("list_subtasks", {}, thread_id = "parent-1", store = store)
    assert f"corrects {first_id}" in listed


def test_correction_limit_from_env(store, monkeypatch):
    monkeypatch.setenv("STUDIO_CUSTOM_MAX_CORRECTIONS", "0")
    _start_turn(store, "Write me a report")
    runner = FakeRunner(store)
    ex("start_subtask", {"title": "A", "instructions": "a"}, thread_id = "parent-1", store = store,
       runner_factory = lambda: runner)
    sid = store.list_for_parent("parent-1")[0]["id"]
    out = ex("start_subtask", {"title": "A2", "instructions": "a", "corrects": sid}, thread_id = "parent-1",
             store = store, runner_factory = lambda: runner)
    assert out.startswith("Not started") and len(runner.calls) == 1


def test_no_corrections_when_user_says_so(store):
    _start_turn(store, "Start a sub-task to write a sentence. Do not correct or redo it.")
    runner = FakeRunner(store)
    ex("start_subtask", {"title": "A", "instructions": "a"}, thread_id = "parent-1", store = store,
       runner_factory = lambda: runner)
    sid = store.list_for_parent("parent-1")[0]["id"]
    out = ex("start_subtask", {"title": "A2", "instructions": "a", "corrects": sid}, thread_id = "parent-1",
             store = store, runner_factory = lambda: runner)
    assert out.startswith("Not started: the user said not to correct")


def test_bad_corrects_id(store):
    _start_turn(store, "go")
    out = ex("start_subtask", {"title": "A", "instructions": "a", "corrects": "nope"}, thread_id = "parent-1",
             store = store, runner_factory = lambda: FakeRunner(store))
    assert out.startswith("Error: corrects must be")


def test_per_turn_cap_and_new_turn_resets(store, monkeypatch):
    monkeypatch.setenv("STUDIO_CUSTOM_MAX_SUBTASKS_PER_TURN", "2")
    _start_turn(store, "go")
    runner = FakeRunner(store)
    outs = [ex("start_subtask", {"title": f"T{i}", "instructions": "x"}, thread_id = "parent-1", store = store,
               runner_factory = lambda: runner) for i in range(3)]
    assert outs[2].startswith("Not started: 2 sub-tasks already ran")
    _start_turn(store, "next message")
    out = ex("start_subtask", {"title": "T", "instructions": "x"}, thread_id = "parent-1", store = store,
             runner_factory = lambda: runner)
    assert out.startswith("Sub-task ")


def test_review_draft_once_per_turn_and_sees_the_subtask_count(store):
    _start_turn(store, "Use exactly one sub-task to get bread facts.")
    runner = FakeRunner(store)
    rt = FakeRedTeamer("passed")
    ex("start_subtask", {"title": "Bread facts", "instructions": "x"}, thread_id = "parent-1", store = store,
       runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    ex("review_draft", {"draft": "d"}, thread_id = "parent-1", store = store, red_teamer_factory = lambda: rt)
    second = ex("review_draft", {"draft": "d2"}, thread_id = "parent-1", store = store, red_teamer_factory = lambda: rt)
    assert "already reviewed" in second
    req = rt.calls[-1]["request"]
    assert "ran 1 sub-task for this request: 'Bread facts'" in req and "The user asked for 1" in req
    assert len([c for c in rt.calls if c["work"].startswith("d")]) == 1


def test_minor_only_review_passes_with_notes(store):
    _start_turn(store, "go")
    runner = FakeRunner(store)
    status, notes = parse_review("VERDICT: ISSUES\n- [MINOR] date stated too firmly")
    rt = FakeRedTeamer(status, notes)
    out = ex("start_subtask", {"title": "A", "instructions": "a"}, thread_id = "parent-1", store = store,
             runner_factory = lambda: runner, red_teamer_factory = lambda: rt)
    assert "PASS with minor notes" in out and "do not start a sub-task" in out
    assert store.list_for_parent("parent-1")[0]["review_status"] == "passed"


@pytest.mark.parametrize("text, status, kept", [
    ("VERDICT: ISSUES\n- [MINOR] a\n- [MINOR] b", "passed", 2),
    ("VERDICT: ISSUES\n- [MINOR] a\n- [MAJOR] b", "flagged", 2),
    ("VERDICT: PASS\n- [MAJOR] invented citation", "flagged", 1),
    ("VERDICT: ISSUES\n- untagged issue", "flagged", 1),
    ("VERDICT: PASS", "passed", 0),
    ("VERDICT: ISSUES\n" + "\n".join(f"- [MAJOR] {i}" for i in range(9)), "flagged", 5),
])
def test_parse_review_severity(text, status, kept):
    got_status, findings = parse_review(text)
    assert got_status == status
    assert len([ln for ln in findings.splitlines() if ln.startswith("-")]) == kept


def test_major_listed_before_minor():
    _, findings = parse_review("VERDICT: ISSUES\n- [MINOR] small\n- [MAJOR] big")
    assert findings.splitlines()[0] == "- [MAJOR] big"


def test_re_review_message_and_limits():
    msg = review_message("req", "work", "a sub-task's instructions", previous_findings = "- [MAJOR] x")
    assert "- [MAJOR] x" in msg and "Do not raise new [MINOR] points" in msg
    assert "corrected version" not in review_message("req", "work", "k")
    assert RE_REVIEW_NOTE.count("{findings}") == 1
    assert red_team_tool_fields("s")["max_tool_calls_per_message"] == 4


def test_review_tool_text():
    assert Review("passed", "").as_tool_text().startswith("Red-team review: PASS (no real issues")
    assert "minor notes" in Review("passed", "- [MINOR] n").as_tool_text()
    assert Review("flagged", "- [MAJOR] m").as_tool_text().startswith("Red-team review: MAJOR ISSUES")


def test_audit_log_written(store, tmp_path):
    _start_turn(store, "go")
    ex("list_subtasks", {}, thread_id = "parent-1", store = store)
    logs = list((tmp_path / "agent-logs").rglob("coordinator-parent-1.jsonl"))
    assert logs
    import json as _json
    line = _json.loads(logs[0].read_text(encoding = "utf-8").splitlines()[-1])
    assert line["tool"] == "list_subtasks" and line["result_head"].startswith("No sub-tasks")


def test_prompts_put_the_users_limits_first():
    assert "the user's own limits come first" in coord.COORDINATOR_PROMPT
    assert "never" in coord.RED_TEAM_COORDINATOR_PROMPT and "minor notes" in coord.RED_TEAM_COORDINATOR_PROMPT
    assert "at most 2 corrections" not in coord.RED_TEAM_COORDINATOR_PROMPT
    props = coord.TOOLS[0]["function"]["parameters"]["properties"]
    assert "corrects" in props


def test_red_team_fields_parse_as_studio_request():
    try:
        from models.inference import ChatCompletionRequest
    except Exception as exc:  # Studio's backend deps not installed here
        pytest.skip(f"Studio backend not importable: {exc}")
    req = ChatCompletionRequest(messages = [{"role": "user", "content": "x"}], stream = True,
                                **red_team_tool_fields("thread-1"))
    assert req.max_tool_calls_per_message == 4 and req.enabled_tools == ["web_search"]
    assert req.permission_mode == "off" and req.confirm_tool_calls is False
