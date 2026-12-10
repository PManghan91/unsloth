# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: tests for the shared tool folder (custom/shared_sandbox.py) against Studio's real sandbox code.

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import custom  # noqa: E402
from custom import shared_sandbox  # noqa: E402

ENV = shared_sandbox.ENV


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """Studio's tools module with the sandbox home in tmp, a fake user home and a clean cache."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "Unsloth"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", str(root))
    monkeypatch.setenv(ENV, "Shared")
    from core.inference import tools as t

    t._workdirs.clear()
    t._claimed_here.clear()
    monkeypatch.setattr(t, "_legacy_sandbox_migrated", False)
    yield SimpleNamespace(t = t, root = root, home = home)
    t._workdirs.clear()
    t._claimed_here.clear()


def _marker(path: Path) -> str:
    return (path / ".unsloth_sandbox").read_text(encoding = "utf-8")


# ---------------------------------------------------------------- setting


@pytest.mark.parametrize("value", [None, "", "  ", "off", "OFF", "per-chat", "0", "false"])
def test_off_values_keep_one_folder_per_chat(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising = False)
    else:
        monkeypatch.setenv(ENV, value)
    assert shared_sandbox.shared_name() is None
    assert shared_sandbox.name_for("chat-1") is None
    assert shared_sandbox.enabled() is False


@pytest.mark.parametrize("value", ["../x", "a b", "_hidden", "con", "Lpt1", "x" * 65, "a/b", "a\\b", "C:"])
def test_bad_names_are_refused(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    assert shared_sandbox.shared_name() is None


@pytest.mark.parametrize("value", ["Shared", "shared-files", "Team_1", "x" * 64])
def test_good_names(monkeypatch, value):
    monkeypatch.setenv(ENV, f"  {value} ")
    assert shared_sandbox.shared_name() == value


def test_projects_and_studio_internal_names_are_left_alone(monkeypatch):
    monkeypatch.setenv(ENV, "Shared")
    for session in [None, "", "project-abc", "_default", "_invalid", 123]:
        assert shared_sandbox.name_for(session) is None
    assert shared_sandbox.name_for("e43425ec-7c79-4123-bf22-17fdff48146f") == "Shared"


# ---------------------------------------------------------------- Studio's sandbox code


def test_every_chat_gets_the_same_folder(tools):
    a = Path(tools.t.get_sandbox_workdir("chat-a"))
    b = Path(tools.t.get_sandbox_workdir("chat-b"))
    assert a == b == tools.root / "Shared"
    assert _marker(a) == "Shared"
    (a / "from_a.txt").write_text("hello", encoding = "utf-8")
    assert Path(tools.t.resolve_sandbox_workdir("chat-c")) == a
    assert (Path(tools.t.resolve_sandbox_workdir("chat-c")) / "from_a.txt").read_text() == "hello"


def test_off_means_upstream_per_chat_folders(tools, monkeypatch):
    monkeypatch.delenv(ENV)
    a = Path(tools.t.get_sandbox_workdir("chat-a"))
    b = Path(tools.t.get_sandbox_workdir("chat-b"))
    assert a == tools.root / "chat-a" and b == tools.root / "chat-b"


def test_deleting_a_chat_never_touches_the_shared_folder(tools):
    shared = Path(tools.t.get_sandbox_workdir("chat-a"))
    (shared / "keep.txt").write_text("x", encoding = "utf-8")
    assert tools.t.session_sandbox_has_files("chat-a") is False  # so the UI never offers to delete them
    assert tools.t.remove_session_sandbox("chat-a", delete_files = True) is False
    assert (shared / "keep.txt").exists()


def test_deleting_a_chat_keeps_an_empty_shared_folder_too(tools):
    shared = Path(tools.t.get_sandbox_workdir("chat-a"))
    assert tools.t.remove_session_sandbox("chat-a") is False
    assert shared.is_dir()


def test_check_failure_keeps_files(monkeypatch):
    import custom.shared_sandbox as mod

    def boom(_):
        raise RuntimeError("broken")

    monkeypatch.setattr(mod, "name_for", boom)
    assert custom.shared_sandbox_keeps("chat-a") is True
    assert custom.shared_sandbox_name("chat-a") is None
    assert custom.shared_sandbox_dir("/tmp", "chat-a") is None


def test_a_deleted_marker_is_written_again(tools):
    shared = Path(tools.t.get_sandbox_workdir("chat-a"))
    (shared / ".unsloth_sandbox").unlink()
    tools.t._workdirs.clear()
    tools.t._claimed_here.clear()
    assert Path(tools.t.get_sandbox_workdir("chat-b")) == shared
    assert _marker(shared) == "Shared"


def test_an_overwritten_marker_is_put_back(tools):
    shared = Path(tools.t.get_sandbox_workdir("chat-a"))
    (shared / ".unsloth_sandbox").write_text("someone-else", encoding = "utf-8")
    tools.t._workdirs.clear()
    tools.t._claimed_here.clear()
    assert Path(tools.t.get_sandbox_workdir("chat-a")) == shared
    assert _marker(shared) == "Shared"


@pytest.mark.skipif(not hasattr(os, "symlink") or sys.platform == "win32", reason = "needs symlinks")
def test_a_linked_shared_folder_is_not_followed(tools, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    tools.root.mkdir(parents = True, exist_ok = True)
    os.symlink(elsewhere, tools.root / "Shared")
    assert shared_sandbox.ensure_dir(str(tools.root), "chat-a") is None
    wd = Path(tools.t.get_sandbox_workdir("chat-a"))
    assert not str(os.path.realpath(wd)).startswith(str(elsewhere))
    assert not (elsewhere / ".unsloth_sandbox").exists()


def test_old_per_chat_folders_stay_where_they_are(tools):
    old = Path(tools.t.get_sandbox_workdir("chat-a"))
    assert old.name == "Shared"
    # A folder from before the switch (one per chat) is not moved or deleted.
    legacy_chat = tools.root / "e43425ec-7c79-4123-bf22-17fdff48146f"
    legacy_chat.mkdir()
    (legacy_chat / "tool_check.txt").write_text("1267650600228229401496703205376", encoding = "utf-8")
    assert tools.t.remove_session_sandbox(legacy_chat.name, delete_files = True) is False
    assert (legacy_chat / "tool_check.txt").exists()


def test_legacy_home_folder_is_not_moved_into_the_shared_folder(tools):
    legacy = tools.home / "studio_sandbox" / "chat-old"
    legacy.mkdir(parents = True)
    (legacy / "old.txt").write_text("old", encoding = "utf-8")
    shared = Path(tools.t.get_sandbox_workdir("chat-old"))
    tools.t._migrate_legacy_sandbox(str(tools.root))
    assert (legacy / "old.txt").exists()
    assert not (shared / "old.txt").exists()


def test_project_chats_keep_upstream_behaviour(tools):
    assert tools.t._sandbox_name("project-abc") == "project-abc"
    assert tools.t._sandbox_name("_default") != "Shared"  # upstream derives a hashed name
    assert tools.t._sandbox_name("chat-a") == "Shared"


# ---------------------------------------------------------------- the note for the model


class Msg(SimpleNamespace):
    pass


def _payload(**extra):
    base = dict(thread_id = "chat-a", session_id = "chat-a", enable_tools = None,
                messages = [Msg(role = "user", content = "save a file")])
    base.update(extra)
    return SimpleNamespace(**base)


@pytest.fixture
def no_coordinator(monkeypatch):
    import custom.coordinator.tools as coord

    monkeypatch.setattr(coord, "prepare_chat_payload", lambda payload: False)


def test_note_names_the_shared_folder(tools, no_coordinator):
    p = _payload()
    custom.prepare_chat_payload(p)
    assert p.messages[0].role == "system"
    assert str(tools.root / "Shared") in p.messages[0].content
    assert "relative" in p.messages[0].content
    assert p.messages[1].content == "save a file"


def test_note_joins_an_existing_system_prompt(tools, no_coordinator):
    p = _payload(messages = [Msg(role = "system", content = "Be brief."), Msg(role = "user", content = "hi")])
    custom.prepare_chat_payload(p)
    assert len(p.messages) == 2
    assert p.messages[0].content.endswith("Be brief.")
    assert "Tool workspace" in p.messages[0].content


@pytest.mark.parametrize("extra", [dict(enable_tools = False), dict(session_id = "project-x"),
                                   dict(session_id = None)])
def test_no_note_when_it_does_not_apply(tools, no_coordinator, extra):
    p = _payload(**extra)
    custom.prepare_chat_payload(p)
    assert [m.role for m in p.messages] == ["user"]


def test_no_note_when_off(tools, no_coordinator, monkeypatch):
    monkeypatch.delenv(ENV)
    p = _payload()
    custom.prepare_chat_payload(p)
    assert [m.role for m in p.messages] == ["user"]


def test_coordinator_chats_get_no_note(tools, monkeypatch):
    import custom.coordinator.tools as coord

    monkeypatch.setattr(coord, "prepare_chat_payload", lambda payload: True)
    p = _payload()
    custom.prepare_chat_payload(p)
    assert [m.role for m in p.messages] == ["user"]


# ---------------------------------------------------------------- hook lines in tools.py


_TOOLS_SRC = (_BACKEND / "core" / "inference" / "tools.py").read_text(encoding = "utf-8")


def _body(name: str) -> str:
    start = _TOOLS_SRC.index(f"def {name}(")
    end = _TOOLS_SRC.index("\ndef ", start + 1)
    return _TOOLS_SRC[start:end]


@pytest.mark.parametrize("func, needle", [
    ("_sandbox_name", 'shared = __import__("custom").shared_sandbox_name(session_id)  # CUSTOM'),
    ("_ensure_session_dir", 'shared = __import__("custom").shared_sandbox_dir(root, session_id)  # CUSTOM'),
    ("_migrate_one_legacy_session", 'if __import__("custom").shared_sandbox_enabled():  # CUSTOM'),
    ("_migrate_legacy_sandbox", 'if __import__("custom").shared_sandbox_enabled():  # CUSTOM'),
    ("remove_session_sandbox", 'if __import__("custom").shared_sandbox_keeps(session_id):  # CUSTOM'),
    ("session_sandbox_has_files", 'if __import__("custom").shared_sandbox_keeps(session_id):  # CUSTOM'),
])
def test_hook_lines_present(func, needle):
    assert needle in _body(func)


def test_marker_name_matches_studio():
    from core.inference import tools as t

    assert t._SANDBOX_MARKER == shared_sandbox._MARKER
