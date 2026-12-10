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
| `subtasks/runner.py` | Runs a sub-task as a real Studio chat (one at a time) and records the result | Phase 2, task 2 |
| `subtasks/studio_bridge.py` | The only sub-task module that touches Studio internals (internal API keys, chat storage, model status) | Phase 2, task 2 |
| `routes.py` | `/api/custom/health`, `/api/custom/subtasks` (create, list, get, cancel) | Phase 2, task 2 |

## Hook lines in upstream files

| File | Line | Why |
|---|---|---|
| `studio/backend/main.py` | `__import__("custom").mount_all(app)  # CUSTOM` (after the scheduled-tasks router) | Mounts `/api/custom`. Failures are logged and skipped, so a broken custom feature never stops Studio starting. |

## Tests

```
cd studio/backend
python -m pytest custom/tests -q
```
