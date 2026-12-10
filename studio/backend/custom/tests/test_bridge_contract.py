# SPDX-License-Identifier: AGPL-3.0-only
# CUSTOM: guards the live bridge against Studio-side contracts that the fake bridge cannot see.

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def test_pick_loaded_model():
    pytest.importorskip("httpx")
    from custom.subtasks.studio_bridge import pick_loaded_model

    assert pick_loaded_model({"data": [{"id": "dealignai/Q", "quant": "Q4_K_M", "loaded": True}]}) == ("dealignai/Q", "Q4_K_M")
    assert pick_loaded_model({"data": [{"id": "a", "loaded": False}, {"id": "b"}]}) == ("b", None)
    assert pick_loaded_model({"data": []}) == (None, None)
    assert pick_loaded_model({}) == (None, None)


def test_inference_only_key_may_call_every_bridge_url():
    """Found live on Nova: /api/inference/status is 403 for inference-only keys."""
    try:
        from utils.keyless_api_access import _INFERENCE_ROUTES
    except Exception as exc:  # Studio's backend deps not installed in this environment
        pytest.skip(f"Studio backend not importable: {exc}")
    from custom.subtasks.studio_bridge import LiveStudioBridge

    missing = [c for c in LiveStudioBridge.CALLS if c not in _INFERENCE_ROUTES]
    assert not missing, f"not allowed for inference-only keys: {missing}"
