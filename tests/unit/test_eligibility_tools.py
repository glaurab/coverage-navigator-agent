"""Screening tools: the arithmetic, the thresholds, and the refusals.

The point of these tests is that a threshold cannot move without someone
noticing. Each case states the household in the test name, so a failure reads
as "a family of three on $30k stopped qualifying for Medi-Cal" rather than
"assert 109.8 == 112.6".
"""

from __future__ import annotations

from datetime import date

import pytest
from google.adk.tools import ToolContext

from app.config import state_keys
from app.schemas.common import ErrorCode
from app.schemas.eligibility import FindingStatus
from app.tools import eligibility
from app.tools.eligibility import (
    calculate_federal_poverty_level_percentage,
    screen_aca_premium_subsidy_eligibility,
    screen_hospital_charity_care_eligibility,
    screen_medicaid_eligibility_for_household,
)

YEAR = 2026


def _findings_by_program(result: dict) -> dict[str, dict]:
    return {f["program_id"]: f for f in result["data"]["findings"]}


# --- calculate_federal_poverty_level_percentage ------------------------------


def test_family_of_three_on_30k_is_1098_percent_fpl_for_medicaid(
    tool_context: ToolContext,
) -> None:
    result = calculate_federal_poverty_level_percentage(
        household_size=3,
        annual_household_income_usd=30_000,
        state_code="CA",
        program_basis="medicaid",
        coverage_year=YEAR,
        tool_context=tool_context,
    )
    assert result["data"]["fpl_percentage"] == 109.8
    assert result["data"]["guideline_year"] == 2026
    assert result["data"]["poverty_line_100_percent_usd"] == 27_320


def test_the_same_family_is_1126_percent_fpl_for_the_marketplace(
    tool_context: ToolContext,
) -> None:
    """Same income, different guideline year. This is the rule people get wrong."""
    result = calculate_federal_poverty_level_percentage(
        household_size=3,
        annual_household_income_usd=30_000,
        state_code="CA",
        program_basis="marketplace",
        coverage_year=YEAR,
        tool_context=tool_context,
    )
    assert result["data"]["fpl_percentage"] == 112.6
    assert result["data"]["guideline_year"] == 2025
    assert any("26 CFR 1.36B-1(h)" in note for note in result["notes"])


def test_alaska_uses_its_own_higher_guideline(tool_context: ToolContext) -> None:
    result = calculate_federal_poverty_level_percentage(
        household_size=1,
        annual_household_income_usd=19_950,
        state_code="AK",
        program_basis="medicaid",
        coverage_year=YEAR,
        tool_context=tool_context,
    )
    assert result["data"]["fpl_percentage"] == 100.0


def test_the_assessment_is_persisted_with_its_citation(
    tool_context: ToolContext,
) -> None:
    result = calculate_federal_poverty_level_percentage(
        household_size=1,
        annual_household_income_usd=15_960,
        state_code="CA",
        program_basis="medicaid",
        coverage_year=YEAR,
        tool_context=tool_context,
    )
    assert result["citations"]
    assert tool_context.state[state_keys.FPL_ASSESSMENT]["fpl_percentage"] == 100.0
    assert tool_context.state[state_keys.APP_FPL_GUIDELINE_YEAR] == 2026


def test_an_unknown_basis_is_an_invalid_input(tool_context: ToolContext) -> None:
    result = calculate_federal_poverty_level_percentage(
        household_size=1,
        annual_household_income_usd=10_000,
        state_code="CA",
        program_basis="food_stamps",
        coverage_year=YEAR,
        tool_context=tool_context,
    )
    assert result["error_code"] == ErrorCode.INVALID_INPUT


def test_stale_tables_stop_the_screen_rather_than_guessing(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eligibility, "today", lambda: date(2028, 3, 1))
    result = calculate_federal_poverty_level_percentage(
        household_size=1,
        annual_household_income_usd=10_000,
        state_code="CA",
        program_basis="medicaid",
        coverage_year=2028,
        tool_context=tool_context,
    )
    assert result["error_code"] == ErrorCode.STALE_REFERENCE_DATA
    assert "aspe.hhs.gov" in result["remediation"]


# --- screen_medicaid_eligibility_for_household -------------------------------


def _screen_medicaid(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {
        "fpl_percentage": 109.8,
        "state_code": "CA",
        "member_ages": [34, 31, 7],
        "is_anyone_pregnant": False,
        "immigration_status_summary": "us_citizen",
        "coverage_year": YEAR,
    }
    kwargs.update(overrides)
    return screen_medicaid_eligibility_for_household(
        tool_context=tool_context, **kwargs
    )


def test_adults_at_110_percent_fpl_clear_the_138_percent_limit(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(_screen_medicaid(tool_context))
    assert findings["medi_cal_adult"]["status"] == FindingStatus.LIKELY_ELIGIBLE
    assert "138" in findings["medi_cal_adult"]["threshold_summary"]


def test_adults_at_150_percent_fpl_do_not(tool_context: ToolContext) -> None:
    findings = _findings_by_program(
        _screen_medicaid(tool_context, fpl_percentage=150.0)
    )
    assert findings["medi_cal_adult"]["status"] == FindingStatus.LIKELY_INELIGIBLE
    assert "Covered California" in findings["medi_cal_adult"]["next_step"]


def test_children_keep_a_higher_limit_than_their_parents(
    tool_context: ToolContext,
) -> None:
    """At 150% FPL the child qualifies and the adults do not. Missing this
    splits a family that could have had the child covered."""
    findings = _findings_by_program(
        _screen_medicaid(tool_context, fpl_percentage=150.0)
    )
    assert findings["medi_cal_child"]["status"] == FindingStatus.LIKELY_ELIGIBLE
    assert findings["medi_cal_adult"]["status"] == FindingStatus.LIKELY_INELIGIBLE


def test_exactly_at_the_limit_counts_as_eligible(tool_context: ToolContext) -> None:
    findings = _findings_by_program(
        _screen_medicaid(tool_context, fpl_percentage=138.0)
    )
    assert findings["medi_cal_adult"]["status"] == FindingStatus.LIKELY_ELIGIBLE


def test_someone_over_sixty_five_is_referred_not_guessed_at(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_medicaid(tool_context, member_ages=[71], fpl_percentage=90.0)
    )
    assert findings["medi_cal_non_magi"]["status"] == FindingStatus.NEEDS_HUMAN_REVIEW
    assert "HICAP" in findings["medi_cal_non_magi"]["next_step"]


def test_pregnancy_adds_both_the_medi_cal_and_mcap_pathways(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_medicaid(tool_context, is_anyone_pregnant=True, fpl_percentage=200.0)
    )
    assert findings["medi_cal_pregnancy"]["status"] == FindingStatus.LIKELY_ELIGIBLE
    assert findings["mcap"]["status"] == FindingStatus.LIKELY_INELIGIBLE


def test_mcap_covers_the_band_above_pregnancy_medi_cal(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_medicaid(tool_context, is_anyone_pregnant=True, fpl_percentage=280.0)
    )
    assert findings["medi_cal_pregnancy"]["status"] == FindingStatus.LIKELY_INELIGIBLE
    assert findings["mcap"]["status"] == FindingStatus.LIKELY_ELIGIBLE


def test_immigration_status_does_not_block_medi_cal_in_california(
    tool_context: ToolContext,
) -> None:
    result = _screen_medicaid(tool_context, immigration_status_summary="undocumented")
    findings = _findings_by_program(result)
    assert findings["medi_cal_adult"]["status"] == FindingStatus.LIKELY_ELIGIBLE
    assert any("regardless of immigration status" in n for n in result["notes"])
    assert any("public charge" in n for n in result["notes"])


def test_a_texas_household_is_refused_rather_than_screened(
    tool_context: ToolContext,
) -> None:
    result = _screen_medicaid(tool_context, state_code="TX")
    assert result["error_code"] == ErrorCode.UNSUPPORTED_JURISDICTION
    assert "healthcare.gov" in result["human_message"]


def test_no_ages_is_a_missing_prerequisite_not_an_empty_answer(
    tool_context: ToolContext,
) -> None:
    result = _screen_medicaid(tool_context, member_ages=[])
    assert result["error_code"] == ErrorCode.INVALID_INPUT
    assert "record_household_profile" in result["remediation"]


def test_an_unresearched_coverage_year_is_refused(tool_context: ToolContext) -> None:
    result = _screen_medicaid(tool_context, coverage_year=2031)
    assert result["error_code"] == ErrorCode.UNSUPPORTED_COVERAGE_YEAR


def test_every_finding_carries_a_citation_and_a_disclaimer(
    tool_context: ToolContext,
) -> None:
    result = _screen_medicaid(tool_context)
    assert "not an eligibility decision" in result["data"]["disclaimer"]
    for finding in result["data"]["findings"]:
        assert finding["citation"].strip()


def test_findings_accumulate_across_screens(tool_context: ToolContext) -> None:
    _screen_medicaid(tool_context)
    before = len(tool_context.state[state_keys.ELIGIBILITY_FINDINGS]["findings"])
    screen_hospital_charity_care_eligibility(
        fpl_percentage=109.8,
        state_code="CA",
        annual_household_income_usd=30_000,
        out_of_pocket_medical_costs_last_12_months_usd=0,
        is_uninsured=True,
        is_rural_hospital=False,
        coverage_year=YEAR,
        tool_context=tool_context,
    )
    after = len(tool_context.state[state_keys.ELIGIBILITY_FINDINGS]["findings"])
    assert after > before


# --- screen_aca_premium_subsidy_eligibility ----------------------------------


def _screen_aca(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {
        "fpl_percentage": 250.0,
        "state_code": "CA",
        "immigration_status_summary": "us_citizen",
        "has_affordable_employer_offer": False,
        "is_eligible_for_medicaid": False,
        "coverage_year": YEAR,
    }
    kwargs.update(overrides)
    return screen_aca_premium_subsidy_eligibility(tool_context=tool_context, **kwargs)


def test_a_household_at_250_percent_fpl_qualifies_for_a_premium_tax_credit(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(_screen_aca(tool_context))
    assert findings["covered_ca_ptc"]["status"] == FindingStatus.LIKELY_ELIGIBLE


def test_the_400_percent_cliff_is_applied_for_2026(tool_context: ToolContext) -> None:
    """The enhanced credits expired at the end of 2025, so the cliff is back."""
    result = _screen_aca(tool_context, fpl_percentage=410.0)
    findings = _findings_by_program(result)
    assert findings["covered_ca_ptc"]["status"] == FindingStatus.LIKELY_INELIGIBLE
    assert "Catastrophic" in findings["covered_ca_ptc"]["next_step"]


def test_a_household_just_under_the_cliff_is_warned_about_it(
    tool_context: ToolContext,
) -> None:
    result = _screen_aca(tool_context, fpl_percentage=395.0)
    assert any("cliff" in note for note in result["notes"])


def test_medi_cal_eligibility_blocks_the_premium_tax_credit(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_aca(tool_context, fpl_percentage=120.0, is_eligible_for_medicaid=True)
    )
    assert findings["covered_ca_ptc"]["status"] == FindingStatus.LIKELY_INELIGIBLE
    assert "Medi-Cal" in findings["covered_ca_ptc"]["next_step"]


def test_an_affordable_employer_offer_blocks_the_credit(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_aca(tool_context, has_affordable_employer_offer=True)
    )
    assert findings["covered_ca_ptc"]["status"] == FindingStatus.LIKELY_INELIGIBLE


def test_undocumented_households_are_pointed_at_medi_cal_not_left_empty_handed(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_aca(tool_context, immigration_status_summary="undocumented")
    )
    ptc = findings["covered_ca_ptc"]
    assert ptc["status"] == FindingStatus.LIKELY_INELIGIBLE
    assert "full-scope Medi-Cal" in ptc["next_step"]


def test_unknown_immigration_status_is_reviewed_by_a_human(
    tool_context: ToolContext,
) -> None:
    findings = _findings_by_program(
        _screen_aca(tool_context, immigration_status_summary="unsure")
    )
    assert findings["covered_ca_ptc"]["status"] == FindingStatus.NEEDS_HUMAN_REVIEW


def test_the_state_subsidy_stops_at_165_percent_fpl(
    tool_context: ToolContext,
) -> None:
    below = _findings_by_program(_screen_aca(tool_context, fpl_percentage=160.0))
    above = _findings_by_program(_screen_aca(tool_context, fpl_percentage=170.0))
    assert below["ca_state_premium_subsidy"]["status"] == FindingStatus.LIKELY_ELIGIBLE
    assert (
        above["ca_state_premium_subsidy"]["status"] == FindingStatus.LIKELY_INELIGIBLE
    )


def test_the_repayment_warning_is_always_surfaced(tool_context: ToolContext) -> None:
    result = _screen_aca(tool_context)
    assert any("repaid" in note for note in result["notes"])


def test_aca_screening_refuses_outside_california(tool_context: ToolContext) -> None:
    assert (
        _screen_aca(tool_context, state_code="NV")["error_code"]
        == ErrorCode.UNSUPPORTED_JURISDICTION
    )


# --- screen_hospital_charity_care_eligibility --------------------------------


def _screen_charity(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {
        "fpl_percentage": 220.0,
        "state_code": "CA",
        "annual_household_income_usd": 60_000.0,
        "out_of_pocket_medical_costs_last_12_months_usd": 0.0,
        "is_uninsured": True,
        "is_rural_hospital": False,
        "coverage_year": YEAR,
    }
    kwargs.update(overrides)
    return screen_hospital_charity_care_eligibility(tool_context=tool_context, **kwargs)


def test_an_uninsured_patient_under_400_percent_fpl_qualifies(
    tool_context: ToolContext,
) -> None:
    finding = _findings_by_program(_screen_charity(tool_context))[
        "hospital_financial_assistance"
    ]
    assert finding["status"] == FindingStatus.LIKELY_ELIGIBLE
    assert "127405" in finding["citation"]


def test_an_insured_patient_with_high_medical_costs_also_qualifies(
    tool_context: ToolContext,
) -> None:
    """More than 10% of income in out-of-pocket costs meets the statutory test."""
    finding = _findings_by_program(
        _screen_charity(
            tool_context,
            is_uninsured=False,
            out_of_pocket_medical_costs_last_12_months_usd=7_000.0,
        )
    )["hospital_financial_assistance"]
    assert finding["status"] == FindingStatus.LIKELY_ELIGIBLE


def test_an_insured_patient_with_low_costs_is_asked_to_total_their_bills(
    tool_context: ToolContext,
) -> None:
    finding = _findings_by_program(
        _screen_charity(
            tool_context,
            is_uninsured=False,
            out_of_pocket_medical_costs_last_12_months_usd=3_000.0,
        )
    )["hospital_financial_assistance"]
    assert finding["status"] == FindingStatus.NEEDS_HUMAN_REVIEW
    assert "10%" in finding["next_step"]


def test_above_400_percent_fpl_the_answer_still_says_it_is_worth_applying(
    tool_context: ToolContext,
) -> None:
    finding = _findings_by_program(_screen_charity(tool_context, fpl_percentage=450.0))[
        "hospital_financial_assistance"
    ]
    assert finding["status"] == FindingStatus.LIKELY_INELIGIBLE
    assert "worth applying" in finding["next_step"]


def test_the_no_asset_test_rule_is_always_stated(tool_context: ToolContext) -> None:
    result = _screen_charity(tool_context)
    assert any("no asset test" in note for note in result["notes"])


def test_rural_hospitals_get_their_own_caveat(tool_context: ToolContext) -> None:
    result = _screen_charity(tool_context, is_rural_hospital=True)
    assert any("Rural hospitals" in note for note in result["notes"])


def test_charity_care_screening_refuses_outside_california(
    tool_context: ToolContext,
) -> None:
    assert (
        _screen_charity(tool_context, state_code="OR")["error_code"]
        == ErrorCode.UNSUPPORTED_JURISDICTION
    )
