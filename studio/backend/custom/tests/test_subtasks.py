# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: tests for custom/subtasks (store + runner). Fake Studio, no GPU.

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import httpx
import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from custom.agents.engine import HelperConfig, HelperEngine  # noqa: E402
from custom.subtasks.runner import SUBTASK_SYSTEM_PROMPT, TITLE_PREFIX, SubtaskRunner, SubtaskSettings  # noqa: E402
from custom.subtasks.store import SubtaskStore  # noqa: E402

from custom.tests.test_agents_engine import FakeStudio, SlowStream, sse, text_chunks  # noqa: E402


class FakeBridge:
    def __init__(self, model = "qwen4", variant = "Q4_K_M", parents = ("parent-1",), project = "proj-9"):
        self.model, self.variant = model, variant
        self.parents = set(parents)
        self.project = project
        self.minted, self.revoked = [], []
        self.chats, self.messages = {}, {}

    def mint_key(self):
        kid = len(self.minted) + 1
        self.minted.append(kid)
        return f"sk-unsloth-internal-{kid}", kid

    def revoke_key(self, key_id):
        self.revoked.append(key_id)

    def active_model(self, token):
        assert token.startswith("sk-unsloth-internal-")
        return self.model, self.variant

    def thread_project(self, thread_id):
        return (thread_id in self.parents, self.project if thread_id in self.parents else None)

    def create_chat(self, thread_id, title, model_id, gguf_variant, project_id, created_at):
        self.chats[thread_id] = dict(title = title, model = model_id, variant = gguf_variant, project = project_id)

    def write_messages(self, thread_id, user_text, answer_text, reasoning, model, started_at, finished_at, source):
        assert finished_at > started_at
        self.messages[thread_id] = dict(user = user_text, answer = answer_text, reasoning = reasoning, source = source)


def make_runner(tmp_path, fake_studio, bridge = None, **settings):
    store = SubtaskStore(tmp_path / "custom.db")
    bridge = bridge or FakeBridge()
    base = HelperConfig(base_url = "http://studio.test", log_dir = tmp_path / "logs")
    factory = lambda cfg, tok, mod: HelperEngine(cfg, tok, mod, transport = httpx.MockTransport(fake_studio))  # noqa: E731
    return SubtaskRunner(store, bridge, base, SubtaskSettings(**settings), engine_factory = factory), store, bridge


# ---------------------------------------------------------------- store


def test_store_roundtrip(tmp_path):
    s = SubtaskStore(tmp_path / "x" / "c.db")
    a = s.create("p1", "First", "do a")
    b = s.create("p1", "Second", "do b")
    s.create("p2", "Other", "do c")
    assert a["status"] == "queued"
    s.update(a["id"], status = "running", child_thread_id = "c-a")
    assert s.get(a["id"])["child_thread_id"] == "c-a"
    assert [r["id"] for r in s.list_for_parent("p1")] == [a["id"], b["id"]]
    assert s.parent_of("c-a") == "p1"
    assert s.parent_of("nope") is None


def test_store_rejects_bad_fields(tmp_path):
    s = SubtaskStore(tmp_path / "c.db")
    a = s.create("p", "t", "i")
    with pytest.raises(ValueError):
        s.update(a["id"], bogus = 1)
    with pytest.raises(ValueError):
        s.update(a["id"], status = "exploded")


def test_store_marks_interrupted(tmp_path):
    s = SubtaskStore(tmp_path / "c.db")
    a = s.create("p", "t", "i")
    b = s.create("p", "t", "i")
    s.update(b["id"], status = "done")
    assert s.mark_interrupted() == 1
    assert s.get(a["id"])["status"] == "failed"
    assert s.get(b["id"])["status"] == "done"


# ---------------------------------------------------------------- runner


def test_subtask_creates_real_chat_and_records_result(tmp_path):
    fake = FakeStudio(sse(*text_chunks("Result of the work.", usage = (300, 40), reasoning = "thinking...")))
    runner, store, bridge = make_runner(tmp_path, fake)
    rec = runner.run("parent-1", "Compare prices", "Compare A and B in a table.")

    assert rec["status"] == "done"
    assert rec["result"] == "Result of the work."
    assert (rec["prompt_tokens"], rec["completion_tokens"]) == (300, 40)
    child = rec["child_thread_id"]
    assert bridge.chats[child] == dict(title = TITLE_PREFIX + "Compare prices", model = "qwen4", variant = "Q4_K_M", project = "proj-9")
    msgs = bridge.messages[child]
    assert msgs["user"] == "Compare A and B in a table."
    assert msgs["answer"] == "Result of the work."
    assert msgs["reasoning"] == "thinking..."
    assert msgs["source"] == {"subtaskId": rec["id"], "parentThreadId": "parent-1"}
    assert store.parent_of(child) == "parent-1"
    # key minted for the run and revoked after
    assert bridge.minted == [1] and bridge.revoked == [1]
    # request: sub-task prompt, thinking on by default, the minted key, the loaded model
    body = json.loads(fake.requests[-1].content)
    assert body["messages"][0]["content"] == SUBTASK_SYSTEM_PROMPT
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["model"] == "qwen4"
    assert body["max_tokens"] == 4096
    assert fake.requests[-1].headers["authorization"] == "Bearer sk-unsloth-internal-1"


def test_thinking_and_budget_overrides(tmp_path):
    fake = FakeStudio(sse(*text_chunks("ok")))
    runner, _, _ = make_runner(tmp_path, fake)
    runner.run("parent-1", "t", "i", max_tokens = 100000, thinking = False)
    body = json.loads(fake.requests[-1].content)
    assert body["max_tokens"] == 16384
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_unknown_parent_is_rejected_without_a_record(tmp_path):
    runner, store, bridge = make_runner(tmp_path, FakeStudio())
    with pytest.raises(LookupError):
        runner.run("missing", "t", "i")
    assert store.list_for_parent("missing") == [] and bridge.minted == []


def test_blank_instructions_rejected(tmp_path):
    runner, _, _ = make_runner(tmp_path, FakeStudio())
    with pytest.raises(ValueError):
        runner.run("parent-1", "t", "   ")


def test_no_model_loaded(tmp_path):
    runner, store, bridge = make_runner(tmp_path, FakeStudio(), bridge = FakeBridge(model = None))
    rec = runner.run("parent-1", "t", "i")
    assert rec["status"] == "failed" and "No model" in rec["error"]
    assert bridge.chats == {} and bridge.revoked == [1]


def test_failed_run_still_leaves_a_readable_chat(tmp_path):
    runner, store, bridge = make_runner(tmp_path, FakeStudio(status = 500))
    rec = runner.run("parent-1", "t", "i")
    assert rec["status"] == "failed"
    assert rec["result"] is None and "HTTP 500" in rec["error"]
    assert "Sub-task" in bridge.messages[rec["child_thread_id"]]["answer"]


def test_truncated_counts_as_done_with_note(tmp_path):
    runner, _, bridge = make_runner(tmp_path, FakeStudio(sse(*text_chunks("partial", finish = "length"))))
    rec = runner.run("parent-1", "t", "i")
    assert rec["status"] == "done"
    assert "token budget" in bridge.messages[rec["child_thread_id"]]["answer"]


def test_cancel_by_id(tmp_path):
    created = threading.Event()
    holder = {}

    def before(i):
        if i == 1:
            created.wait(5)
            runner.cancel(holder["id"])

    fake = FakeStudio(stream = SlowStream(text_chunks("a b c d e f"), before_each = before))
    runner, store, bridge = make_runner(tmp_path, fake)

    def on_created(rec):
        holder["id"] = rec["id"]
        assert rec["status"] == "running" and rec["child_thread_id"]
        assert runner.running_ids() == [rec["id"]]
        created.set()

    rec = runner.run("parent-1", "t", "i", on_created = on_created)
    assert rec["status"] == "cancelled"
    assert runner.running_ids() == []
    assert runner.cancel(rec["id"]) is False  # already finished
    assert bridge.revoked == [1]


def test_bridge_exception_marks_failed_and_revokes(tmp_path):
    class Boom(FakeBridge):
        def create_chat(self, *a, **k):
            raise RuntimeError("db locked")

    runner, store, bridge = make_runner(tmp_path, FakeStudio(sse(*text_chunks("ok"))), bridge = Boom())
    with pytest.raises(RuntimeError):
        runner.run("parent-1", "t", "i")
    (rec,) = store.list_for_parent("parent-1")
    assert rec["status"] == "failed" and "db locked" in rec["error"]
    assert bridge.revoked == [1]


def test_title_defaults_and_is_trimmed(tmp_path):
    runner, _, bridge = make_runner(tmp_path, FakeStudio(sse(*text_chunks("ok"))))
    rec = runner.run("parent-1", "   ", "i")
    assert bridge.chats[rec["child_thread_id"]]["title"] == TITLE_PREFIX + "Sub-task"
    rec = runner.run("parent-1", "x" * 500, "i")
    assert len(bridge.chats[rec["child_thread_id"]]["title"]) == len(TITLE_PREFIX) + 120
