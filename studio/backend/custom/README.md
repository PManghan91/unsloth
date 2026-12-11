# studio/backend/custom

Paul's additions to Unsloth Studio (fork `PManghan91/unsloth`, branch `custom`). Docs, scripts and
tests for the whole setup live in the private repo `PManghan91/studio-custom`.

Rules:
- All custom backend code lives here; frontend code lives in `studio/frontend/src/features/custom/`.
- Edits to upstream files are single lines marked `# CUSTOM` (or `// CUSTOM`), listed below, so a
  rebase onto a new release conflicts in as few places as possible.

## Modules

| Module | What | Since |
|---|---|---|
| `agents/engine.py` | Helper engine: runs one throwaway helper chat against Studio's API with a token budget, timeout, depth limit, cancel and transcript | Phase 2, task 1 |
| `subtasks/store.py` | Parent/child links for sub-task chats, in `studio_custom.db` next to the account's `studio.db` | Phase 2, task 2 |
| `subtasks/runner.py` | Runs a sub-task as a real Studio chat (one at a time) and records the result. Since task 5 sub-tasks use every built-in tool + MCP, unattended (`permission_mode` off, no prompts, OS sandbox kept) in the coordinator's workspace; the chat shows their tool calls | Phase 2, tasks 2, 5 |
| `subtasks/studio_bridge.py` | The only sub-task module that touches Studio internals (internal API keys, chat storage, model status). Tools need a full internal key: Studio turns tools off for inference-only keys | Phase 2, tasks 2, 5 |
| `routes.py` | `/api/custom/health` (features, `shared_folder`), `/api/custom/subtasks` (create, list, get, cancel), `/api/custom/coordinator/...` (switch, sidebar state, arm) | Phase 2, tasks 2-4 |
| `state.py` | Per-account store and runner shared by the routes and the coordinator tools | Phase 2, tasks 3-4 |
| `coordinator/tools.py` | Coordinator mode: rewrites a coordinator chat's request (only our tools + instruction), and runs `start_subtask` / `list_subtasks` / `read_subtask` | Phase 2, tasks 3-4 |
| `coordinator/turns.py` | Per-reply limits enforced in code: the user's "exactly N sub-tasks" / "do not redo", one correction per sub-task, 8 sub-tasks per reply, one review_draft; audit log of coordinator tool calls | Redo limits (2026-12-11) |
| `coordinator/red_team.py` | Red-teamer: hidden adversarial review (web search only, no prompts) of each sub-task result and the coordinator's draft (`review_draft`); per-tree switch, on by default | Phase 2, task 6 |
| `shared_sandbox.py` | One tool folder shared by every chat (`<sandbox home>\<name>`, Nova: `M:\Unsloth\Shared`), on when env `STUDIO_CUSTOM_SHARED_SANDBOX` names it. Project chats keep their project's folder. Deleting a chat never deletes or offers to delete the shared folder; the move of old `~/studio_sandbox` folders is skipped. Tool chats get one system line naming the folder | Shared folder (2026-12-10) |
| `studio/frontend/src/features/custom/` | Coordinator pill in the composer; sub-task chats nested under their coordinator in the sidebar, with status and stop | Phase 2, tasks 3-4 |

## Hook lines in upstream files

| File | Line | Why |
|---|---|---|
| `studio/backend/main.py` | `__import__("custom").mount_all(app)  # CUSTOM` (after the scheduled-tasks router) | Mounts `/api/custom`. Failures are logged and skipped, so a broken custom feature never stops Studio starting. |
| `studio/backend/routes/inference.py` | `__import__("custom").prepare_chat_payload(payload)  # CUSTOM` in `produce_openai_chat_completions`, after the developer-to-system loop | A coordinator chat's request gets only the coordinator tools and its instruction. |
| `studio/backend/routes/inference.py` | `tools = __import__("custom").select_tools(payload, tools)  # CUSTOM` in `_select_request_tools`, just before `delegated = _delegated_tool_names.get()` | Replaces the tool list for coordinator chats. |
| `studio/backend/core/inference/tools.py` | `_ALWAYS_SAFE_TOOLS = _ALWAYS_SAFE_TOOLS \| __import__("custom").SAFE_TOOL_NAMES  # CUSTOM` after the set | Our tools never ask for approval (they only start/read our own chats). |
| `studio/backend/core/inference/tools.py` | two lines in `execute_tool`, after the `update_memory` branch | Runs our tools. |
| `studio/backend/core/inference/tools.py` | three lines at the top of `_sandbox_name` (`shared_sandbox_name`) | Every chat's folder name is the shared one. |
| `studio/backend/core/inference/tools.py` | three lines at the top of `_ensure_session_dir` (`shared_sandbox_dir`) | Creates the shared folder and keeps its ownership marker, so Studio never steps aside to a new folder. |
| `studio/backend/core/inference/tools.py` | two lines in `remove_session_sandbox` and in `session_sandbox_has_files` (`shared_sandbox_keeps`) | Deleting a chat never removes the shared folder or offers to delete its files. Fails closed. |
| `studio/backend/core/inference/tools.py` | two lines in `_migrate_one_legacy_session` and in `_migrate_legacy_sandbox` (`shared_sandbox_enabled`) | Old `~/studio_sandbox` folders are not moved while the folder is shared. |
| `studio/frontend/src/components/assistant-ui/thread.tsx` | import + `<CoordinatorPill .../>` and `<RedTeamPill .../>` after `<ComputerUsePill .../>` | The Coordinator and Red team pills. |
| `studio/frontend/src/components/app-sidebar.tsx` | import + `return customSidebarRow(item, variant, openChatItem, (` ... `));` in `renderChatSidebarItem` | Nests sub-task chats under their coordinator. |

Each hook calls a function that catches its own errors, so Studio behaves as upstream if ours breaks.
`custom/tests/test_coordinator.py` and `custom/tests/test_shared_sandbox.py` check the backend hook
lines are still in place after a rebase.

## Tests

```
cd studio/backend
python -m pytest custom/tests -q
```
