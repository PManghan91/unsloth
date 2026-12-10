# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: one tool workspace shared by every chat (Paul, 2026-12-10: "Yes, one shared folder.").
#
# Upstream gives each chat its own folder, <sandbox root>\<chat id>. With this on, every chat that
# is not in a Studio Project uses <sandbox root>\Shared instead (on Nova: M:\Unsloth\Shared).
# Project chats keep their project's workspace, as upstream does.
#
# Setting: env STUDIO_CUSTOM_SHARED_SANDBOX = the shared folder's name, e.g. "Shared" (letters, digits,
# "-" and "_", up to 64, not starting with "_"). Unset, empty or "off": one folder per chat (upstream).
# Nova sets it as a User env var.
#
# Because the folder belongs to every chat, deleting a chat never deletes it or offers to delete
# its files, and the move of pre-2026 folders from ~/studio_sandbox is skipped (it would land a
# single old chat's files in the shared folder).

import logging
import os
import re

_log = logging.getLogger("studio_custom")

ENV = "STUDIO_CUSTOM_SHARED_SANDBOX"
SUGGESTED_NAME = "Shared"
_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_\-]{0,63}\Z")
_OFF = frozenset({"0", "off", "false", "no", "none", "per-chat"})
_WINDOWS_DEVICE_NAMES = frozenset(
    ["con", "prn", "aux", "nul"] + [f"com{i}" for i in range(1, 10)] + [f"lpt{i}" for i in range(1, 10)]
)
# Studio's own names that are not a chat: the no-session fallback and the invalid-id bucket.
_NOT_A_CHAT = frozenset({"_default", "_invalid"})
_PROJECT_PREFIX = "project-"
_MARKER = ".unsloth_sandbox"  # = tools._SANDBOX_MARKER

_warned: set = set()


def shared_name() -> "str | None":
    """The shared folder's name, or None when each chat should keep its own folder."""
    value = (os.environ.get(ENV) or "").strip()
    if not value or value.lower() in _OFF:
        return None
    if not _NAME_RE.match(value) or value.lower() in _WINDOWS_DEVICE_NAMES:
        if value not in _warned:
            _warned.add(value)
            _log.warning("studio-custom: %s=%r is not a usable folder name; each chat keeps its own folder", ENV, value)
        return None
    return value


def enabled() -> bool:
    return shared_name() is not None


def name_for(session_id) -> "str | None":
    """The folder name to use for this tool session, or None to leave it to Studio."""
    if not session_id or not isinstance(session_id, str):
        return None
    if session_id in _NOT_A_CHAT or session_id.startswith(_PROJECT_PREFIX):
        return None
    return shared_name()


def _write_marker(path: str, name: str) -> None:
    """Studio's ownership marker, so its checks treat the folder as this session's. Never through a link."""
    marker = os.path.join(path, _MARKER)
    try:
        if os.path.islink(marker):
            os.unlink(marker)
        elif os.path.isfile(marker):
            with open(marker, encoding = "utf-8") as fh:
                if fh.read(256).strip() == name:
                    return
        flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(marker, flags, 0o600)
        try:
            os.write(fd, name.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        _log.warning("studio-custom: could not write the shared folder's marker in %s", path)


def ensure_dir(root: str, session_id) -> "str | None":
    """Create <root>/<shared name> and return it, or None to let Studio pick (also on any doubt)."""
    name = name_for(session_id)
    if not name or not root:
        return None
    path = os.path.join(root, name)
    if os.path.islink(path) or (os.path.exists(path) and not os.path.isdir(path)):
        _log.warning("studio-custom: %s is a link or a file, not a folder; using one folder per chat", path)
        return None
    os.makedirs(path, exist_ok = True)
    # A tool may have deleted or overwritten the marker; without it Studio would step aside to a new folder.
    _write_marker(path, name)
    return path


def workspace_note(payload) -> "str | None":
    """One line for the model, so it saves files where it can (relative paths), not elsewhere on the drive."""
    if getattr(payload, "enable_tools", None) is False:
        return None
    name = name_for(getattr(payload, "session_id", None))
    if not name:
        return None
    try:
        from core.inference.tools import sandbox_root

        folder = os.path.join(sandbox_root(), name)
    except Exception:  # noqa: BLE001
        folder = name
    return (
        f"Tool workspace: your python and terminal tools run in the folder {folder}, which every chat "
        "shares, so files from other chats may already be there. Save files there with plain relative "
        "names (for example report.txt or downloads/page.html). Nothing outside that folder can be read "
        "or written."
    )
