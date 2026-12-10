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
| `routes.py` | `/api/custom/health`, `/api/custom/subtasks` (create, list, get, cancel), `/api/custom/coordinator/...` (switch, sidebar state, arm) | Phase 2, tasks 2-4 |
| `state.py` | Per-account store and runner shared by the routes and the coordinator tools | Phase 2, tasks 3-4 |
| `coordinator/tools.py` | Coordinator mode: rewrites a coordinator chat's request (only our tools + instruction), and runs `start_subtask` / `list_subtasks` / `read_subtask` | Phase 2, tasks 3-4 |
| `coordinator/red_team.py` | Red-teamer: hidden adversarial review (web search only, no prompts) of each sub-task result and the coordinator's draft (`review_draft`); per-tree switch, on by default | Phase 2, task 6 |
| `studio/frontend/src/features/custom/` | Coordinator pill in the composer; sub-task chats nested under their coordinator in the sidebar, with status and stop | Phase 2, tasks 3-4 |

## Hook lines in upstream files

| File | Line | Why |
|---|---|---|
| `studio/backend/main.py` | `__import__("custom").mount_all(app)  # CUSTOM` (after the scheduled-tasks router) | Mounts `/api/custom`. Failures are logged and skipped, so a broken custom feature never stops Studio starting. |
| `studio/backend/routes/inference.py` | `__import__("custom").prepare_chat_payload(payload)  # CUSTOM` in `produce_openai_chat_completions`, after the developer-to-system loop | A coordinator chat's request gets only the coordinator tools and its instruction. |
| `studio/backend/routes/inference.py` | `tools = __import__("custom").select_tools(payload, tools)  # CUSTOM` in `_select_request_tools`, just before `delegated = _delegated_tool_names.get()` | Replaces the tool list for coordinator chats. |
| `studio/backend/core/inference/tools.py` | `_ALWAYS_SAFE_TOOLS = _ALWAYS_SAFE_TOOLS \| __import__("custom").SAFE_TOOL_NAMES  # CUSTOM` after the set | Our tools never ask for approval (they only start/read our own chats). |
| `studio/backend/core/inference/tools.py` | two lines in `execute_tool`, after the `update_memory` branch | Runs our tools. |
| `studio/frontend/src/components/assistant-ui/thread.tsx` | import + `<CoordinatorPill .../>` and `<RedTeamPill .../>` after `<ComputerUsePill .../>` | The Coordinator and Red team pills. |
| `studio/frontend/src/components/app-sidebar.tsx` | import + `return customSidebarRow(item, variant, openChatItem, (` ... `));` in `renderChatSidebarItem` | Nests sub-task chats under their coordinator. |

Each hook calls a function that catches its own errors, so Studio behaves as upstream if ours breaks.
`custom/tests/test_coordinator.py` checks the backend hook lines are still in place after a rebase.

## Tests

```
cd studio/backend
python -m pytest custom/tests -q
```
