# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: Paul's studio-custom additions. Nothing in upstream Studio imports this package
# except the lines marked "# CUSTOM" (see README.md for the list).
#
# Keep this file light: core/inference/tools.py imports it while Studio starts. Everything else is
# imported lazily, and every entry point fails safe (Studio behaves as upstream if ours breaks).

import logging

_log = logging.getLogger("studio_custom")

# Coordinator tools: added to Studio's never-needs-approval set (they only start/read our own chats).
SAFE_TOOL_NAMES = frozenset({"start_subtask", "list_subtasks", "read_subtask", "review_draft"})


def mount_all(app) -> None:
    """Called from the "# CUSTOM" line in main.py."""
    try:
        from custom import state
        from custom.routes import mount

        state.set_app(app)
        mount(app)
        _log.info("studio-custom: routes mounted at /api/custom")
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: could not mount custom routes; Studio continues without them")


def prepare_chat_payload(payload) -> None:
    """Hook in routes/inference.py produce_openai_chat_completions: coordinator chats get their
    tools and instructions; other chats with tools get one line saying where the shared folder is."""
    coordinator = False
    try:
        from custom.coordinator.tools import prepare_chat_payload as prepare

        coordinator = bool(prepare(payload))
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: coordinator prepare failed; request left unchanged")
    if coordinator:
        return
    try:
        from custom.coordinator.tools import _prepend_system
        from custom.shared_sandbox import workspace_note

        note = workspace_note(payload)
        if note and getattr(payload, "messages", None):
            _prepend_system(payload, note)
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: shared folder note failed; request left unchanged")


# Shared tool folder (custom/shared_sandbox.py). Called from "# CUSTOM" lines in
# core/inference/tools.py; each returns the upstream answer (None/False) if anything goes wrong.


def shared_sandbox_name(session_id):
    """Hook in tools._sandbox_name: the shared folder's name for a chat, or None for upstream's."""
    try:
        from custom.shared_sandbox import name_for

        return name_for(session_id)
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: shared folder name failed; using one folder per chat")
        return None


def shared_sandbox_dir(root, session_id):
    """Hook in tools._ensure_session_dir: create and return the shared folder, or None for upstream's."""
    try:
        from custom.shared_sandbox import ensure_dir

        return ensure_dir(root, session_id)
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: shared folder setup failed; using one folder per chat")
        return None


def shared_sandbox_enabled() -> bool:
    """Hooks in the legacy-folder move: skipped while every chat shares one folder."""
    try:
        from custom.shared_sandbox import enabled

        return enabled()
    except Exception:  # noqa: BLE001
        return False


def select_tools(payload, tools):
    """Hook in routes/inference.py _select_request_tools: coordinator chats get only our tools."""
    try:
        from custom.coordinator.tools import select_tools as select

        return select(payload, tools)
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: coordinator tool selection failed; tools left unchanged")
        return tools


def execute_tool(name, arguments, *, cancel_event = None, thread_id = None) -> str:
    """Hook in core/inference/tools.py execute_tool, for SAFE_TOOL_NAMES only."""
    try:
        from custom.coordinator.tools import execute

        return execute(name, arguments, cancel_event = cancel_event, thread_id = thread_id)
    except Exception as exc:  # noqa: BLE001
        _log.exception("studio-custom: coordinator tool %s failed", name)
        return f"Error: {name} failed ({type(exc).__name__}: {exc})."


def shared_sandbox_keeps(session_id) -> bool:
    """Hooks in remove_session_sandbox / session_sandbox_has_files: True means "this chat's folder is
    the shared one, so deleting the chat must not touch it". Fails closed: on any error, keep files."""
    try:
        from custom.shared_sandbox import name_for

        return name_for(session_id) is not None
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: shared folder check failed; keeping the chat's files")
        return True
