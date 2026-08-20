"""Integration tests talk to a real model, so they need real configuration.

``agents-cli playground`` and ``agents-cli eval`` load ``.env`` for you; pytest
does not, so without this the tests fail with "No API key was provided" -- a
message that reads like a broken agent rather than a missing environment. Load
the same ``.env`` the rest of the tooling uses, then skip rather than fail when
nothing is configured, because a contributor without project credentials should
still be able to run the unit suite and see a clean result.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def _configured() -> bool:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return True
    return bool(
        os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")
        and os.environ.get("GOOGLE_CLOUD_PROJECT")
    )


@pytest.fixture(scope="session", autouse=True)
def model_credentials() -> None:
    """Load ``.env`` and skip the module if no model backend is configured."""
    load_dotenv(REPO_ROOT / ".env")
    if not _configured():
        pytest.skip(
            "No model backend configured. Set GOOGLE_CLOUD_PROJECT and "
            "GOOGLE_GENAI_USE_VERTEXAI (or GEMINI_API_KEY) in .env to run the "
            "integration tests.",
            allow_module_level=True,
        )
