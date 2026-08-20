"""The tool result envelope every tool in this agent returns.

Two rules hold across the whole tool layer:

* **No tool raises.** An exception escaping a tool becomes an opaque
  ``ToolException`` in the transcript, which the model can only react to by
  guessing. A structured failure, by contrast, tells it exactly what went wrong
  and what to do next.
* **Every result is a plain JSON-serialisable dict** with a ``status``
  discriminator, so ``result["status"] == "error"`` is a reliable check in
  callbacks, evals and tests without any knowledge of the specific tool.

Pydantic models here describe the contract rather than produce it: helpers
return dicts directly (ADK function tools must), and the models are used in
tests to assert that every tool's output actually validates against the
contract.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(StrEnum):
    """Machine-readable failure reasons.

    The set is small on purpose. Each value implies a different recovery, and
    the agent's instructions tell it what to do for each one, so adding a code
    means adding a recovery strategy.
    """

    INVALID_INPUT = "INVALID_INPUT"
    """The arguments were malformed or out of range. The model should correct
    them, usually after asking the user one clarifying question."""

    MISSING_PREREQUISITE = "MISSING_PREREQUISITE"
    """An earlier step has not run yet. ``remediation`` names the tool to call
    first."""

    UNSUPPORTED_JURISDICTION = "UNSUPPORTED_JURISDICTION"
    """The household is outside the states this agent has rules for. The user
    must be handed off, not guessed at."""

    UNSUPPORTED_COVERAGE_YEAR = "UNSUPPORTED_COVERAGE_YEAR"
    """No researched rule set exists for the requested benefit year."""

    STALE_REFERENCE_DATA = "STALE_REFERENCE_DATA"
    """The poverty guidelines or program thresholds in this build are too old
    to answer with. Screening must stop rather than quote last year's numbers."""

    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    """The request is outside what a benefits screener may do -- clinical
    advice, legal advice, or a determination only an agency can make."""

    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    """A human has to approve before this action can proceed."""

    CORPUS_UNAVAILABLE = "CORPUS_UNAVAILABLE"
    """The document corpus could not be reached, or is not configured in this
    environment. Distinct from a search that ran and found nothing: that is a
    success with no passages, and the honest answer is "not in my sources".
    This one means the sources were never consulted, so the agent must not
    answer from memory and pretend either way."""

    INTERNAL_ERROR = "INTERNAL_ERROR"
    """An unexpected exception. The user-facing message never leaks the
    traceback; it goes to the logs instead."""


class ToolSuccess(BaseModel):
    """A successful tool result."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    data: dict[str, Any]
    notes: list[str] = Field(
        default_factory=list,
        description=(
            "Caveats the agent must surface to the user, such as which "
            "guideline year was applied or which rule is county-specific."
        ),
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Authorities backing this result, quoted verbatim to the user.",
    )


class ToolFailure(BaseModel):
    """A failed tool result. Never an exception, always a value."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: ErrorCode
    human_message: str = Field(
        description="Plain-language explanation, safe to read out to the user verbatim."
    )
    remediation: str = Field(
        description="The concrete next step the agent should take to recover."
    )


def succeed(
    payload: BaseModel,
    notes: list[str] | None = None,
    citations: list[str] | None = None,
) -> dict[str, Any]:
    """Wrap a validated payload model as a success dict."""
    return ToolSuccess(
        data=payload.model_dump(mode="json"),
        notes=notes or [],
        citations=citations or [],
    ).model_dump(mode="json")


def fail(error_code: ErrorCode, human_message: str, remediation: str) -> dict[str, Any]:
    """Build a failure dict. Prefer this over ``raise`` anywhere inside a tool."""
    return ToolFailure(
        error_code=error_code,
        human_message=human_message,
        remediation=remediation,
    ).model_dump(mode="json")


def is_error(result: dict[str, Any]) -> bool:
    """True if a tool result is a failure. Safe on any dict."""
    return result.get("status") == "error"
