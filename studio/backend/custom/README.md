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

## Hook lines in upstream files

None yet.

## Tests

```
cd studio/backend
python -m pytest custom/tests -q
```
