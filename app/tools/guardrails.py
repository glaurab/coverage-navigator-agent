"""The ``@guided_tool`` decorator: the single place tool failures are shaped.

Without it, each tool would need its own try/except and each would drift. With
it, the contract is enforced once:

* nothing escapes as an exception -- known domain errors map to the right
  :class:`~app.schemas.common.ErrorCode`, everything else becomes
  ``INTERNAL_ERROR`` with the traceback going to the logs and *not* to the user
* the return value is always the envelope dict, verified in-process, so a tool
  that forgets to call :func:`~app.schemas.common.succeed` fails loudly in
  tests instead of quietly returning a bare payload to the model
* the last failure is recorded in ``temp:`` state, which the observability
  plugin reads without persisting anything

``functools.wraps`` keeps ``__name__``, ``__doc__`` and ``__annotations__``
intact, which is what ADK reads to build the function declaration sent to the
model -- decorating a tool must not change how the model sees it.
"""

from __future__ import annotations

import enum
import functools
import logging
import re
from collections.abc import Callable
from typing import Any, ParamSpec

from google.adk.tools import ToolContext
from pydantic import ValidationError

from app.config import state_keys
from app.data.fpl import FplBasis, StaleReferenceDataError
from app.data.programs import (
    ImmigrationStatus,
    ProgramId,
    TaxFilingStatus,
    UnsupportedCoverageYearError,
)
from app.schemas.application import EscalationReason, EscalationUrgency
from app.schemas.common import ErrorCode, ToolFailure, ToolSuccess, fail

logger = logging.getLogger(__name__)

P = ParamSpec("P")

_GENERIC_REMEDIATION = (
    "Tell the user this step could not be completed, and offer to connect them "
    "with a human navigator using escalate_to_human_navigator."
)

_COERCED_ENUMS: dict[str, type[enum.Enum]] = {
    cls.__name__: cls
    for cls in (
        EscalationReason,
        EscalationUrgency,
        FplBasis,
        ImmigrationStatus,
        ProgramId,
        TaxFilingStatus,
    )
}
"""Every enum a tool builds from a model-supplied string. Kept honest by
``tests/unit/test_tool_declarations.py``, which walks each tool's source for
enum coercions and fails if one is missing here or undocumented in a docstring."""


def _validate_envelope(tool_name: str, result: Any) -> dict[str, Any]:
    """Assert a tool returned the envelope, converting a breach into a failure."""
    if not isinstance(result, dict):
        logger.error(
            "Tool %s returned %s, not a dict. Tools must return the envelope.",
            tool_name,
            type(result).__name__,
        )
        return fail(
            ErrorCode.INTERNAL_ERROR,
            "Something went wrong on our side while running that step.",
            _GENERIC_REMEDIATION,
        )
    try:
        if result.get("status") == "error":
            ToolFailure.model_validate(result)
        else:
            ToolSuccess.model_validate(result)
    except ValidationError:
        logger.exception("Tool %s returned a malformed envelope: %r", tool_name, result)
        return fail(
            ErrorCode.INTERNAL_ERROR,
            "Something went wrong on our side while running that step.",
            _GENERIC_REMEDIATION,
        )
    return result


_INVALID_ENUM = re.compile(r"is not a valid (?P<enum>\w+)")


def _enum_remediation(exc: Exception) -> str | None:
    """Turn "'medi_cal' is not a valid ProgramId" into the list of valid values.

    Python's own message names the enum class, which means nothing to the model:
    it cannot import ``ProgramId`` to see the options, so it guesses, and it
    guesses repeatedly. Observed in a live run, one model spent eleven
    consecutive calls trying ``medi_cal``, ``medi-cal``, ``medical``,
    ``MEDI_CAL``, ``magi``, ``calheers`` and six more before giving up and
    escalating. Naming the valid values in the error turns that into one retry.

    Args:
        exc: The exception raised by an enum coercion.

    Returns:
        A remediation naming the valid values, or None if the exception was not
        a failed coercion of an enum this module knows about.
    """
    match = _INVALID_ENUM.search(str(exc))
    if match is None:
        return None
    enum_type = _COERCED_ENUMS.get(match.group("enum"))
    if enum_type is None:
        return None
    values = ", ".join(f'"{member.value}"' for member in enum_type)
    return (
        f"Call this tool again with one of exactly these values: {values}. "
        "Do not reformat, abbreviate or translate them, and do not invent a value."
    )


def _find_tool_context(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ToolContext | None:
    """Locate the ToolContext. ADK passes it by keyword; tests may pass it positionally."""
    candidate = kwargs.get("tool_context")
    if isinstance(candidate, ToolContext):
        return candidate
    return next((a for a in args if isinstance(a, ToolContext)), None)


def _remember_failure(
    context: ToolContext | None, tool_name: str, result: dict[str, Any]
) -> None:
    """Stash the failure in temp state for the observability plugin to read."""
    if context is None:
        return
    try:
        context.state[state_keys.TEMP_LAST_TOOL_ERROR] = {
            "tool": tool_name,
            "error_code": result["error_code"],
        }
    except Exception:
        logger.debug(
            "Could not record last tool error for %s", tool_name, exc_info=True
        )


def guided_tool(func: Callable[P, dict[str, Any]]) -> Callable[P, dict[str, Any]]:
    """Enforce the tool result contract on ``func``.

    Args:
        func: A synchronous ADK function tool that returns the result envelope.

    Returns:
        The same function, wrapped so that it can only ever return a valid
        envelope dict.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
        tool_name = func.__name__
        try:
            result = _validate_envelope(tool_name, func(*args, **kwargs))
        except StaleReferenceDataError as exc:
            logger.warning("Stale reference data in %s: %s", tool_name, exc)
            result = fail(
                ErrorCode.STALE_REFERENCE_DATA,
                str(exc),
                "Do not estimate. Tell the user these figures are out of date and point "
                "them to aspe.hhs.gov/poverty-guidelines and their county social services "
                "office for current limits.",
            )
        except UnsupportedCoverageYearError as exc:
            logger.warning("Unsupported coverage year in %s: %s", tool_name, exc)
            result = fail(
                ErrorCode.UNSUPPORTED_COVERAGE_YEAR,
                str(exc),
                "Ask the user which benefit year they need and retry with a supported year, "
                "or escalate if the year they need is not covered.",
            )
        except (ValueError, ValidationError) as exc:
            logger.info("Invalid input to %s: %s", tool_name, exc)
            result = fail(
                ErrorCode.INVALID_INPUT,
                f"That input could not be used: {exc}",
                _enum_remediation(exc)
                or "Ask the user one short clarifying question, then call this tool "
                "again with corrected values. Do not invent a value.",
            )
        except Exception:
            logger.exception("Unhandled exception in tool %s", tool_name)
            result = fail(
                ErrorCode.INTERNAL_ERROR,
                "Something went wrong on our side while running that step.",
                _GENERIC_REMEDIATION,
            )

        if result.get("status") == "error":
            _remember_failure(_find_tool_context(args, kwargs), tool_name, result)
        return result

    return wrapper
