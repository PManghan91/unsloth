# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: the only module in custom/subtasks that imports Studio internals. If an upstream release
# renames something, fix it here.

"""Real StudioBridge: short-lived internal API keys, model status, and chat storage."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

KEY_NAME = "studio-custom subtask"


def pick_loaded_model(payload: dict) -> tuple[Optional[str], Optional[str]]:
    """First loaded model from /api/inference/loaded-models: (id, quant)."""
    for m in (payload or {}).get("data") or []:
        if m.get("loaded", True) and m.get("id"):
            return m["id"], m.get("quant") or None
    return None, None


class LiveStudioBridge:
    def __init__(self, base_url: str, account, key_lifetime_s: int = 2 * 60 * 60):
        self.base_url = base_url.rstrip("/")
        self.account = account
        self.key_lifetime_s = key_lifetime_s

    # -------------------------------------------------------------- keys (as core/inference/studio_tools_mcp.py)

    def mint_key(self, tools: bool = False) -> tuple[str, Optional[int]]:
        """Inference-only unless the sub-task uses tools: Studio switches every server-side tool off
        for inference-only keys (auth/authentication.py), so tools need a full internal key, as the
        data-recipe workflow mints. Either way it lives 2 h at most and is revoked after the run."""
        from auth import storage

        record = storage.get_account_by_id(self.account.account_id)
        if record is None:
            raise RuntimeError("the account is missing or disabled")
        expires = datetime.now(timezone.utc) + timedelta(seconds = self.key_lifetime_s)
        token, row = storage.create_api_key(
            username = record.username,
            name = KEY_NAME,
            expires_at = expires.isoformat(),
            internal = True,
            expect_gen = getattr(self.account, "credential_gen", None),
            account_id = None if record.is_owner else record.account_id,
            access = storage.API_KEY_ACCESS_FULL if tools else storage.API_KEY_ACCESS_INFERENCE,
        )
        return token, (row or {}).get("id")

    def revoke_key(self, key_id: Optional[int]) -> None:
        if key_id is None:
            return
        from auth import storage

        try:
            storage.delete_internal_api_key(key_id)
        except Exception:  # noqa: BLE001 - it still expires on its own
            logger.exception("studio-custom: could not revoke sub-task key %s", key_id)

    # -------------------------------------------------------------- model

    # Every Studio URL this bridge (and the engine) calls with the inference-only key. Inference-only
    # keys may only call routes in utils.keyless_api_access._INFERENCE_ROUTES; a unit test checks this.
    CALLS = (("GET", "/api/inference/loaded-models"), ("POST", "/v1/chat/completions"))

    def active_model(self, token: str) -> tuple[Optional[str], Optional[str]]:
        # Not /api/inference/status: inference-only keys get 403 there.
        r = httpx.get(
            f"{self.base_url}/api/inference/loaded-models",
            headers = {"Authorization": f"Bearer {token}"},
            timeout = 15,
            trust_env = False,
        )
        r.raise_for_status()
        return pick_loaded_model(r.json())

    # -------------------------------------------------------------- chats

    def thread_project(self, thread_id: str) -> tuple[bool, Optional[str]]:
        from storage import studio_db

        row = studio_db.get_chat_thread(thread_id)
        if not row:
            return False, None
        return True, row.get("projectId") or row.get("project_id")

    def create_chat(self, thread_id, title, model_id, gguf_variant, project_id, created_at) -> None:
        from storage import studio_db

        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": title,
                "modelType": "base",
                "modelId": model_id,
                "modelGgufVariant": gguf_variant,
                "createdAt": created_at,
                "updatedAt": created_at,
                "projectId": project_id,
                "archived": False,
            }
        )

    def write_messages(self, thread_id, user_text, answer_text, reasoning, model, started_at, finished_at, source,
                       parts = None) -> None:
        from storage import studio_db

        user_id, answer_id = str(uuid.uuid4()), str(uuid.uuid4())
        body = list(parts) if parts else [{"type": "text", "text": answer_text}]
        parts = []
        metadata = {
            "customSubtask": source,
            "responseDetails": {
                "modelId": model,
                "modelLabel": model,
                "responseModelId": model,
                "providerName": "Local model",
                "providerType": "local",
                "startedAt": started_at,
                "finishedAt": finished_at,
                "durationMs": finished_at - started_at,
                "toolCalls": [],
            },
        }
        if reasoning.strip():
            parts.append({"type": "reasoning", "text": reasoning})
            seconds = max(0, round((finished_at - started_at) / 1000))
            metadata.update(reasoningDuration = seconds, reasoningDurations = [seconds])
        parts.extend(body)
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": user_id,
                    "threadId": thread_id,
                    "parentId": None,
                    "role": "user",
                    "content": [{"type": "text", "text": user_text}],
                    "metadata": {"customSubtask": source},
                    "createdAt": started_at,
                },
                {
                    "id": answer_id,
                    "threadId": thread_id,
                    "parentId": user_id,
                    "role": "assistant",
                    "content": parts,
                    "metadata": metadata,
                    "createdAt": finished_at,
                },
            ],
            return_rows = False,
        )
