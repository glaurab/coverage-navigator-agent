"""The tool contract: nothing raises, everything validates, nothing leaks."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from app.config import state_keys
from app.data.fpl import StaleReferenceDataError
from app.data.programs import UnsupportedCoverageYearError
from app.schemas.common import ErrorCode, ToolFailure, fail, succeed
from app.schemas.eligibility import FplAssessment
from app.tools.guardrails import guided_tool

SECRET = "internal-connection-string-do-not-leak"


def _assessment() -> FplAssessment:
    return FplAssessment(
        household_size=1,
        state_code="CA",
        region="contiguous_48_and_dc",
        basis="medicaid",
        coverage_year=2026,
        guideline_year=2026,
        guideline_effective_from="2026-01-13",
        annual_income_usd=15_960,
        poverty_line_100_percent_usd=15_960,
        fpl_percentage=100.0,
        citation="test citation",
        source_url="https://example.invalid",
    )


@guided_tool
def _ok_tool() -> dict[str, Any]:
    """A tool that behaves."""
    return succeed(_assessment())


@guided_tool
def _explodes() -> dict[str, Any]:
    """A tool that raises something unexpected."""
    raise RuntimeError(SECRET)


@guided_tool
def _bad_value() -> dict[str, Any]:
    """A tool whose inputs were nonsense."""
    raise ValueError("household_size must be at least 1")


@guided_tool
def _stale() -> dict[str, Any]:
    """A tool whose reference data is too old."""
    raise StaleReferenceDataError("the tables are out of date")


@guided_tool
def _bad_year() -> dict[str, Any]:
    """A tool asked about an unresearched year."""
    raise UnsupportedCoverageYearError("no rules for 2031")


@guided_tool
def _returns_a_string() -> dict[str, Any]:
    """A tool that forgot the envelope."""
    return "just a string"  # type: ignore[return-value]


@guided_tool
def _returns_a_bare_dict() -> dict[str, Any]:
    """A tool that returned a payload instead of an envelope."""
    return {"fpl_percentage": 100.0}


@guided_tool
def _fails_cleanly(tool_context: ToolContext) -> dict[str, Any]:
    """A tool that reports a structured failure."""
    return fail(
        ErrorCode.MISSING_PREREQUISITE, "nothing on file", "call the other tool first"
    )


def test_success_passes_through_unchanged() -> None:
    result = _ok_tool()
    assert result["status"] == "success"
    assert result["data"]["fpl_percentage"] == 100.0


def test_unexpected_exception_becomes_an_internal_error() -> None:
    result = _explodes()
    assert result["error_code"] == ErrorCode.INTERNAL_ERROR
    ToolFailure.model_validate(result)


def test_internal_error_never_leaks_the_exception_text() -> None:
    result = _explodes()
    assert SECRET not in result["human_message"]
    assert SECRET not in result["remediation"]


def test_value_error_becomes_invalid_input_and_keeps_the_detail() -> None:
    result = _bad_value()
    assert result["error_code"] == ErrorCode.INVALID_INPUT
    assert "household_size" in result["human_message"]


def test_stale_reference_data_is_its_own_error_code() -> None:
    result = _stale()
    assert result["error_code"] == ErrorCode.STALE_REFERENCE_DATA
    assert "aspe.hhs.gov" in result["remediation"]


def test_unsupported_year_is_its_own_error_code() -> None:
    assert _bad_year()["error_code"] == ErrorCode.UNSUPPORTED_COVERAGE_YEAR


def test_a_non_dict_return_is_caught_rather_than_reaching_the_model() -> None:
    assert _returns_a_string()["error_code"] == ErrorCode.INTERNAL_ERROR


def test_a_bare_payload_is_caught_rather_than_reaching_the_model() -> None:
    assert _returns_a_bare_dict()["error_code"] == ErrorCode.INTERNAL_ERROR


def test_failures_are_recorded_in_temp_state_only(tool_context: ToolContext) -> None:
    _fails_cleanly(tool_context=tool_context)
    recorded = tool_context.state[state_keys.TEMP_LAST_TOOL_ERROR]
    assert recorded == {
        "tool": "_fails_cleanly",
        "error_code": ErrorCode.MISSING_PREREQUISITE,
    }
    assert state_keys.TEMP_LAST_TOOL_ERROR.startswith("temp:")


def test_decorator_preserves_what_adk_shows_the_model() -> None:
    """ADK builds the function declaration from the name and docstring."""
    assert _ok_tool.__name__ == "_ok_tool"
    assert _ok_tool.__doc__ == "A tool that behaves."
    assert _ok_tool.__wrapped__ is not None
