"""Which model runs which agent, and why.

Seven agents do not need one model. Intake is a conversation with a stressed
person and wants speed; eligibility reasoning decides whether someone is told
they qualify for medical coverage and wants the strongest reasoning available;
turning a checklist into structured items is extraction and wants the cheapest
model that can hold a schema. Routing all three to the same model means paying
pro prices for extraction or accepting flash-quality reasoning about somebody's
health coverage. Neither is acceptable, so the routing is explicit and lives
here rather than being scattered across ``app/agent.py``.

Every ID below was called against the live Vertex AI catalogue in the target
project before being written down -- ``gemini-3-pro``, ``gemini-3.5-pro``,
``gemini-3.6-pro``, ``gemini-3.7-flash-lite`` and ``gemini-3.6-flash-lite`` all
return 404 there, so plausible-looking names are not evidence. Each tier is
overridable by environment variable so a deployment can be pinned or downgraded
without a code change, and ``retry_options`` is attached centrally because a
transient 503 from one specialist should not surface to the user as a failed
screening.
"""

from __future__ import annotations

import os
from typing import Final

from google.adk.models import Gemini
from google.genai import types

# --- Tiers -------------------------------------------------------------------
# Named by the job, not by the vendor's marketing tier, so that swapping the
# underlying ID later does not make the call sites read as lies.

REASONING_MODEL: Final = os.environ.get(
    "CNAV_REASONING_MODEL", "gemini-3.1-pro-preview"
)
"""Decisions a person will act on: eligibility calls, form field mapping,
critique of a draft. Slowest and dearest tier, used by three agents."""

CONVERSATION_MODEL: Final = os.environ.get(
    "CNAV_CONVERSATION_MODEL", "gemini-3.7-flash"
)
"""Turn-taking with the user: intake, retrieval, the submission gate. These are
latency-sensitive and the hard thinking has already happened elsewhere."""

EXTRACTION_MODEL: Final = os.environ.get(
    "CNAV_EXTRACTION_MODEL", "gemini-3.5-flash-lite"
)
"""Schema-shaped work with a single obvious answer: reading a document
catalogue into a checklist. The cheapest tier that reliably holds a schema."""

# --- Shared client behaviour --------------------------------------------------

_RETRY_OPTIONS: Final = types.HttpRetryOptions(attempts=3)


def gemini(model: str) -> Gemini:
    """Build the ADK model wrapper with this project's retry policy applied.

    Args:
        model: A Gemini model ID from one of the tiers above.

    Returns:
        A configured ``Gemini`` instance.
    """
    return Gemini(model=model, retry_options=_RETRY_OPTIONS)


ALL_TIERS: Final = (REASONING_MODEL, CONVERSATION_MODEL, EXTRACTION_MODEL)

__all__ = [
    "ALL_TIERS",
    "CONVERSATION_MODEL",
    "EXTRACTION_MODEL",
    "REASONING_MODEL",
    "gemini",
]
