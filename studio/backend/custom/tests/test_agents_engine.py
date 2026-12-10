# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: tests for custom/agents/engine.py. They need only httpx and pytest (no GPU, no server).

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from custom.agents import engine as eng  # noqa: E402
from custom.agents.engine import (  # noqa: E402
    HELPER_HEADER,
    HelperBusy,
    HelperConfig,
    HelperDepthExceeded,
    HelperEngine,
)


# ---------------------------------------------------------------- fake Studio


def sse(*chunks: dict, done: bool = True) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    if done:
        body += "data: [DONE]\n\n"
    return body.encode()


def text_chunks(text: str, finish: str = "stop", usage = (50, 7), reasoning: str = "") -> list[dict]:
    out = []
    if reasoning:
        out.append({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]})
    for word in text.split(" "):
        out.append({"choices": [{"index": 0, "delta": {"content": word + " "}}]})
    out.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    out.append({"choices": [], "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})
    return out


class FakeStudio:
    """Records requests and answers with a canned SSE stream."""

    def __init__(self, body: bytes = b"", status: int = 200, stream = None):
        self.requests: list[httpx.Request] = []
        self.body = body
        self.status = status
        self.stream = stream

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, text = "nope")
        if self.stream is not None:
            return httpx.Response(200, headers = {"content-type": "text/event-stream"}, stream = self.stream)
        return httpx.Response(200, headers = {"content-type": "text/event-stream"}, content = self.body)

    @property
    def last_json(self) -> dict:
        return json.loads(self.requests[-1].content)


class SlowStream(httpx.SyncByteStream):
    """Yields one chunk at a time, calling a hook before each."""

    def __init__(self, chunks: list[dict], before_each = None, delay: float = 0.0):
        self.chunks = chunks
        self.before_each = before_each
        self.delay = delay

    def __iter__(self):
        for i, c in enumerate(self.chunks):
            if self.before_each:
                self.before_each(i)
            if self.delay:
                time.sleep(self.delay)
            yield f"data: {json.dumps(c)}\n\n".encode()
        yield b"data: [DONE]\n\n"


def make_engine(fake, tmp_path, **cfg) -> HelperEngine:
    config = HelperConfig(base_url = "http://studio.test", log_dir = tmp_path / "logs", **cfg)
    return HelperEngine(
        config,
        token_provider = lambda: "sk-unsloth-test",
        model_provider = lambda: "qwen4-test",
        transport = httpx.MockTransport(fake),
    )


# ---------------------------------------------------------------- happy path


def test_returns_short_answer_and_usage(tmp_path):
    fake = FakeStudio(sse(*text_chunks("Three bullets about cats.", usage = (120, 9))))
    r = make_engine(fake, tmp_path).run("Summarise", context = "A long document about cats.")
    assert r.status == "ok" and r.ok
    assert r.text == "Three bullets about cats."
    assert (r.prompt_tokens, r.completion_tokens) == (120, 9)
    assert r.model == "qwen4-test"
    assert "Three bullets about cats." in r.as_tool_text()
    assert "120+9 tokens" in r.as_tool_text()


def test_request_shape(tmp_path):
    fake = FakeStudio(sse(*text_chunks("ok")))
    make_engine(fake, tmp_path).run("Do X", context = "CTX", max_tokens = 300)
    req = fake.requests[-1]
    assert req.url == "http://studio.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-unsloth-test"
    assert req.headers[HELPER_HEADER] == "1"
    body = fake.last_json
    assert body["stream"] is True
    assert body["max_tokens"] == 300
    assert body["model"] == "qwen4-test"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tools" not in body  # helpers get no tools, so they cannot delegate
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user"]
    assert "Task:\nDo X" in body["messages"][1]["content"]
    assert "Context:\nCTX" in body["messages"][1]["content"]


def test_fresh_context_only_task_without_context(tmp_path):
    fake = FakeStudio(sse(*text_chunks("ok")))
    make_engine(fake, tmp_path).run("Just this")
    assert fake.last_json["messages"][1]["content"] == "Just this"


def test_thinking_flag_and_reasoning_not_returned(tmp_path):
    fake = FakeStudio(sse(*text_chunks("Final.", reasoning = "secret chain of thought")))
    eng_ = make_engine(fake, tmp_path)
    r = eng_.run("Q", thinking = True)
    assert fake.last_json["chat_template_kwargs"] == {"enable_thinking": True}
    assert r.text == "Final."
    assert "secret" not in r.as_tool_text()
    saved = json.loads(Path(r.transcript_path).read_text(encoding = "utf-8"))
    assert saved["reasoning"] == "secret chain of thought"


# ---------------------------------------------------------------- budget


@pytest.mark.parametrize("asked,expected", [(None, 1024), (50, 50), (999999, 4096), (1, 16)])
def test_token_budget_is_clamped(tmp_path, asked, expected):
    fake = FakeStudio(sse(*text_chunks("ok")))
    make_engine(fake, tmp_path).run("Q", max_tokens = asked)
    assert fake.last_json["max_tokens"] == expected


def test_length_finish_marks_truncated(tmp_path):
    fake = FakeStudio(sse(*text_chunks("partial answer", finish = "length")))
    r = make_engine(fake, tmp_path).run("Q")
    assert r.status == "truncated" and r.ok
    assert "token budget" in r.as_tool_text()


# ---------------------------------------------------------------- depth


def test_helper_request_cannot_start_helper(tmp_path):
    fake = FakeStudio(sse(*text_chunks("ok")))
    with pytest.raises(HelperDepthExceeded):
        make_engine(fake, tmp_path).run("Q", is_helper_request = True)
    assert fake.requests == []


def test_nested_call_from_inside_a_helper_is_refused(tmp_path):
    seen = {}
    engine = None

    def nested(i):
        if i == 0:
            try:
                engine.run("nested")
            except HelperDepthExceeded:
                seen["refused"] = True

    fake = FakeStudio(stream = SlowStream(text_chunks("outer"), before_each = nested))
    engine = make_engine(fake, tmp_path)
    r = engine.run("outer task")
    assert r.ok and seen.get("refused") is True


# ---------------------------------------------------------------- cancel / timeout


def test_cancel_mid_stream(tmp_path):
    cancel = threading.Event()
    fake = FakeStudio(stream = SlowStream(text_chunks("one two three four five six"),
                                          before_each = lambda i: cancel.set() if i == 2 else None))
    r = make_engine(fake, tmp_path).run("Q", cancel_event = cancel)
    assert r.status == "cancelled" and not r.ok
    assert "cancelled" in r.as_tool_text()


def test_cancel_before_start_returns_cancelled(tmp_path):
    cancel = threading.Event()
    cancel.set()
    fake = FakeStudio(sse(*text_chunks("ok")))
    r = make_engine(fake, tmp_path).run("Q", cancel_event = cancel)
    assert r.status == "cancelled"


def test_timeout(tmp_path):
    fake = FakeStudio(stream = SlowStream(text_chunks("a b c d e f g h"), delay = 0.05))
    r = make_engine(fake, tmp_path, timeout_s = 0.12).run("Q")
    assert r.status == "timeout"
    assert "No result within" in r.error


# ---------------------------------------------------------------- one at a time


def test_one_helper_at_a_time(tmp_path):
    release = threading.Event()
    started = threading.Event()

    def hold(i):
        if i == 0:
            started.set()
            release.wait(5)

    fake1 = FakeStudio(stream = SlowStream(text_chunks("first"), before_each = hold))
    e1 = make_engine(fake1, tmp_path)
    out = {}
    t = threading.Thread(target = lambda: out.setdefault("r", e1.run("first")))
    t.start()
    assert started.wait(5)
    e2 = make_engine(FakeStudio(sse(*text_chunks("second"))), tmp_path, queue_wait_s = 0.1)
    with pytest.raises(HelperBusy):
        e2.run("second")
    release.set()
    t.join(5)
    assert out["r"].ok
    # Once the first finishes, the next one runs.
    assert e2.run("second").ok


# ---------------------------------------------------------------- errors


def test_http_error_is_reported_not_raised(tmp_path):
    r = make_engine(FakeStudio(status = 401), tmp_path).run("Q")
    assert r.status == "error" and "HTTP 401" in r.error


def test_connection_error_is_reported(tmp_path):
    def boom(request):
        raise httpx.ConnectError("refused", request = request)

    config = HelperConfig(base_url = "http://studio.test", log_dir = tmp_path)
    r = HelperEngine(config, token_provider = lambda: "k", transport = httpx.MockTransport(boom)).run("Q")
    assert r.status == "error" and "ConnectError" in r.error


def test_empty_answer_is_an_error(tmp_path):
    r = make_engine(FakeStudio(sse(*text_chunks("", usage = (5, 0)))), tmp_path).run("Q")
    # text_chunks("") yields one " " content chunk, which strips to empty
    assert r.status == "error" and "empty" in r.error


def test_stream_error_chunk(tmp_path):
    fake = FakeStudio(sse({"error": {"message": "model unloaded"}}))
    r = make_engine(fake, tmp_path).run("Q")
    assert r.status == "error" and "model unloaded" in r.error


def test_blank_task_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_engine(FakeStudio(), tmp_path).run("   ")


def test_no_model_provider_omits_model(tmp_path):
    fake = FakeStudio(sse(*text_chunks("ok")))
    config = HelperConfig(base_url = "http://studio.test", log_dir = tmp_path)
    HelperEngine(config, token_provider = lambda: "k", transport = httpx.MockTransport(fake)).run("Q")
    assert "model" not in fake.last_json


# ---------------------------------------------------------------- transcripts / config


def test_transcript_written_for_every_outcome(tmp_path):
    ok = make_engine(FakeStudio(sse(*text_chunks("fine"))), tmp_path).run("T1", context = "C1")
    bad = make_engine(FakeStudio(status = 500), tmp_path).run("T2")
    for r, status in ((ok, "ok"), (bad, "error")):
        data = json.loads(Path(r.transcript_path).read_text(encoding = "utf-8"))
        assert data["status"] == status
        assert data["run_id"] == r.run_id
        assert data["finished"]
    data = json.loads(Path(ok.transcript_path).read_text(encoding = "utf-8"))
    assert data["task"] == "T1" and data["context"] == "C1" and data["answer"].strip() == "fine"
    assert data["request"]["messages"][0]["role"] == "system"


def test_no_log_dir_means_no_transcript(tmp_path):
    fake = FakeStudio(sse(*text_chunks("ok")))
    config = HelperConfig(base_url = "http://studio.test", log_dir = None)
    r = HelperEngine(config, token_provider = lambda: "k", transport = httpx.MockTransport(fake)).run("Q")
    assert r.ok and r.transcript_path is None


def test_config_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("STUDIO_CUSTOM_AGENT_BASE_URL", "http://x:9/")
    monkeypatch.setenv("STUDIO_CUSTOM_AGENT_MAX_TOKENS_CAP", "2048")
    monkeypatch.setenv("STUDIO_CUSTOM_AGENT_TIMEOUT_S", "30")
    monkeypatch.setenv("STUDIO_CUSTOM_AGENT_LOG_DIR", str(tmp_path / "L"))
    cfg = HelperConfig.from_env()
    assert cfg.base_url == "http://x:9"
    assert cfg.max_tokens_cap == 2048 and cfg.timeout_s == 30.0
    assert cfg.log_dir == tmp_path / "L"
    assert cfg.default_max_tokens == 1024


def test_sse_parser_ignores_noise():
    lines = [": keepalive", "", "event: x", 'data: {"a": 1}', "data: not json", "data: [DONE]", 'data: {"b": 2}']
    assert list(eng.iter_sse_json(lines)) == [{"a": 1}]
