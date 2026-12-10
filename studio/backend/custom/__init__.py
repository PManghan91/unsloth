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
    """Hook in routes/inference.py produce_openai_chat_completions: coordinator chats only."""
    try:
        from custom.coordinator.tools import prepare_chat_payload as prepare

        prepare(payload)
    except Exception:  # noqa: BLE001
        _log.exception("studio-custom: coordinator prepare failed; request left unchanged")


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
