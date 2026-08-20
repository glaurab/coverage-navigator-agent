"""Intake tools: what they accept, what they refuse, and what they warn about."""

from __future__ import annotations

from google.adk.tools import ToolContext

from app.config import state_keys
from app.schemas.common import ErrorCode
from app.tools.intake import record_household_profile, record_income_details


def _record_profile(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {
        "household_size": 3,
        "member_ages": [34, 31, 7],
        "state_code": "CA",
        "county": "Fresno",
        "tax_filing_status": "married_filing_jointly",
        "immigration_status_summary": "us_citizen",
        "is_anyone_pregnant": False,
        "has_current_health_coverage": False,
    }
    kwargs.update(overrides)
    return record_household_profile(tool_context=tool_context, **kwargs)


def test_profile_is_recorded_and_persisted(tool_context: ToolContext) -> None:
    result = _record_profile(tool_context)
    assert result["status"] == "success"
    assert result["data"]["state_code"] == "CA"
    assert tool_context.state[state_keys.HOUSEHOLD_PROFILE]["county"] == "Fresno"
    assert tool_context.state[state_keys.USER_COUNTY] == "Fresno"


def test_county_is_remembered_across_sessions(tool_context: ToolContext) -> None:
    _record_profile(tool_context)
    assert state_keys.USER_COUNTY.startswith("user:")


def test_household_size_must_match_the_ages_given(tool_context: ToolContext) -> None:
    result = _record_profile(tool_context, household_size=4)
    assert result["error_code"] == ErrorCode.INVALID_INPUT
    assert "member ages" in result["human_message"]


def test_a_bad_enum_value_is_an_invalid_input_not_a_crash(
    tool_context: ToolContext,
) -> None:
    result = _record_profile(tool_context, tax_filing_status="its_complicated")
    assert result["error_code"] == ErrorCode.INVALID_INPUT


def test_state_code_is_normalised(tool_context: ToolContext) -> None:
    assert _record_profile(tool_context, state_code="ca")["data"]["state_code"] == "CA"


def test_an_unsupported_state_is_recorded_but_flagged(
    tool_context: ToolContext,
) -> None:
    result = _record_profile(tool_context, state_code="TX")
    assert result["status"] == "success"
    assert any("healthcare.gov" in note for note in result["notes"])


def test_pregnancy_prompts_the_household_size_caveat(
    tool_context: ToolContext,
) -> None:
    result = _record_profile(tool_context, is_anyone_pregnant=True)
    assert any("expected children" in note for note in result["notes"])


def test_someone_over_sixty_five_triggers_the_non_magi_warning(
    tool_context: ToolContext,
) -> None:
    result = _record_profile(
        tool_context, household_size=1, member_ages=[71], tax_filing_status="single"
    )
    assert any("non-MAGI" in note for note in result["notes"])


def test_annual_income_is_used_verbatim_when_reported(
    tool_context: ToolContext,
) -> None:
    result = record_income_details(
        monthly_earned_income_usd=1_000.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=42_000.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    assert result["data"]["projected_annual_income_usd"] == 42_000.0
    assert result["data"]["basis"] == "reported_annual"


def test_monthly_income_is_extrapolated_net_of_deductions(
    tool_context: ToolContext,
) -> None:
    result = record_income_details(
        monthly_earned_income_usd=2_000.0,
        monthly_unearned_income_usd=500.0,
        monthly_pre_tax_deductions_usd=100.0,
        reported_annual_income_usd=0.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    assert result["data"]["projected_annual_income_usd"] == 28_800.0
    assert result["data"]["basis"] == "monthly_x12"
    assert any("extrapolated" in note for note in result["notes"])


def test_deductions_cannot_push_projected_income_negative(
    tool_context: ToolContext,
) -> None:
    result = record_income_details(
        monthly_earned_income_usd=500.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=900.0,
        reported_annual_income_usd=0.0,
        income_is_variable=True,
        tool_context=tool_context,
    )
    assert result["data"]["projected_annual_income_usd"] == 0.0


def test_variable_income_gets_the_medi_cal_versus_covered_ca_caveat(
    tool_context: ToolContext,
) -> None:
    result = record_income_details(
        monthly_earned_income_usd=1_800.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=0.0,
        income_is_variable=True,
        tool_context=tool_context,
    )
    assert any("variable" in note.lower() for note in result["notes"])


def test_negative_income_is_rejected(tool_context: ToolContext) -> None:
    result = record_income_details(
        monthly_earned_income_usd=-5.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=0.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    assert result["error_code"] == ErrorCode.INVALID_INPUT


def test_income_is_persisted_for_later_stages(tool_context: ToolContext) -> None:
    record_income_details(
        monthly_earned_income_usd=1_000.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=0.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    assert tool_context.state[state_keys.INCOME_DETAILS]["basis"] == "monthly_x12"
