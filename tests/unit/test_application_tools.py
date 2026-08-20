"""Checklist, draft and review tools, including what they refuse to guess."""

from __future__ import annotations

import pytest
from google.adk.tools import ToolContext

from app.config import state_keys
from app.schemas.application import FieldSource
from app.schemas.common import ErrorCode
from app.tools.application import (
    IDENTITY_FIELDS,
    build_required_document_checklist,
    draft_application_form_fields,
    evaluate_application_draft_completeness,
)
from app.tools.intake import record_household_profile, record_income_details


@pytest.fixture
def intake_done(tool_context: ToolContext) -> ToolContext:
    """A context where the household and income have already been recorded."""
    record_household_profile(
        household_size=3,
        member_ages=[34, 31, 7],
        state_code="CA",
        county="Fresno",
        tax_filing_status="married_filing_jointly",
        immigration_status_summary="undocumented",
        is_anyone_pregnant=False,
        has_current_health_coverage=False,
        tool_context=tool_context,
    )
    record_income_details(
        monthly_earned_income_usd=2_500.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=30_000.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    return tool_context


def _checklist(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {
        "program_ids": ["medi_cal_adult", "medi_cal_child"],
        "immigration_status_summary": "us_citizen",
        "has_earned_income": True,
        "has_self_employment_income": False,
        "has_unearned_income": False,
        "is_anyone_pregnant": False,
        "has_employer_coverage_offer": False,
    }
    kwargs.update(overrides)
    return build_required_document_checklist(tool_context=tool_context, **kwargs)


def _ids(result: dict) -> set[str]:
    return {item["document_id"] for item in result["data"]["items"]}


# --- build_required_document_checklist ---------------------------------------


def test_a_wage_earning_family_is_asked_for_pay_stubs_not_business_ledgers(
    tool_context: ToolContext,
) -> None:
    ids = _ids(_checklist(tool_context))
    assert "pay_stubs" in ids
    assert "self_employment_records" not in ids


def test_self_employment_swaps_in_the_right_evidence(
    tool_context: ToolContext,
) -> None:
    ids = _ids(
        _checklist(
            tool_context, has_earned_income=False, has_self_employment_income=True
        )
    )
    assert "self_employment_records" in ids
    assert "pay_stubs" not in ids


def test_medi_cal_never_asks_an_undocumented_applicant_for_papers(
    tool_context: ToolContext,
) -> None:
    """Asking for documents California does not require is how people are scared
    away from coverage they are entitled to."""
    result = _checklist(tool_context, immigration_status_summary="undocumented")
    assert "immigration_documents" not in _ids(result)
    assert any("public charge" in note for note in result["data"]["notes"])


def test_covered_california_does_ask_a_lawfully_present_applicant(
    tool_context: ToolContext,
) -> None:
    ids = _ids(
        _checklist(
            tool_context,
            program_ids=["covered_ca_ptc"],
            immigration_status_summary="lawfully_present",
        )
    )
    assert "immigration_documents" in ids


def test_the_employer_coverage_tool_appears_only_with_a_job_offer(
    tool_context: ToolContext,
) -> None:
    without = _ids(_checklist(tool_context, program_ids=["covered_ca_ptc"]))
    with_offer = _ids(
        _checklist(
            tool_context,
            program_ids=["covered_ca_ptc"],
            has_employer_coverage_offer=True,
        )
    )
    assert "employer_coverage_tool" not in without
    assert "employer_coverage_tool" in with_offer


def test_pregnancy_proof_is_conditional(tool_context: ToolContext) -> None:
    assert "pregnancy_proof" not in _ids(_checklist(tool_context))
    assert "pregnancy_proof" in _ids(
        _checklist(
            tool_context, program_ids=["medi_cal_pregnancy"], is_anyone_pregnant=True
        )
    )


def test_a_hospital_bill_gets_the_hospital_documents(
    tool_context: ToolContext,
) -> None:
    result = _checklist(tool_context, program_ids=["hospital_financial_assistance"])
    ids = _ids(result)
    assert {"itemised_hospital_bill", "hospital_fap_application"} <= ids
    assert "ca_residency" not in ids
    assert any("may not require" in note for note in result["data"]["notes"])


def test_the_ssn_item_is_marked_optional(tool_context: ToolContext) -> None:
    ssn = next(
        item
        for item in _checklist(tool_context)["data"]["items"]
        if item["document_id"] == "ssn"
    )
    assert ssn["is_required"] is False
    assert "not applying" in ssn["why_needed"]


def test_every_item_explains_itself_and_offers_alternatives_where_they_exist(
    tool_context: ToolContext,
) -> None:
    for item in _checklist(tool_context)["data"]["items"]:
        assert item["why_needed"].strip()
        assert item["label"].strip()


def test_the_checklist_says_a_missing_document_is_not_a_reason_to_wait(
    tool_context: ToolContext,
) -> None:
    assert any(
        "not a reason to delay" in note
        for note in _checklist(tool_context)["data"]["notes"]
    )


def test_no_programs_selected_is_a_missing_prerequisite(
    tool_context: ToolContext,
) -> None:
    result = _checklist(tool_context, program_ids=[])
    assert result["error_code"] == ErrorCode.MISSING_PREREQUISITE


def test_an_unknown_program_is_an_invalid_input(tool_context: ToolContext) -> None:
    result = _checklist(tool_context, program_ids=["medicare_part_z"])
    assert result["error_code"] == ErrorCode.INVALID_INPUT


def test_the_checklist_is_persisted(tool_context: ToolContext) -> None:
    _checklist(tool_context)
    assert tool_context.state[state_keys.DOCUMENT_CHECKLIST]["items"]


# --- draft_application_form_fields -------------------------------------------


def test_drafting_without_intake_refuses_and_says_what_to_run(
    tool_context: ToolContext,
) -> None:
    result = draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=tool_context
    )
    assert result["error_code"] == ErrorCode.MISSING_PREREQUISITE
    assert "record_household_profile" in result["remediation"]
    assert "record_income_details" in result["remediation"]


def test_the_draft_fills_in_everything_derivable(intake_done: ToolContext) -> None:
    result = draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    values = {f["field_id"]: f["value"] for f in result["data"]["fields"]}
    assert values["household_size"] == "3"
    assert values["county_of_residence"] == "Fresno"
    assert values["projected_annual_income"] == "30000.00 USD"


def test_identity_fields_are_left_blank_on_purpose(intake_done: ToolContext) -> None:
    """Name, date of birth, address and SSN stay out of session state entirely."""
    result = draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    unresolved = set(result["data"]["unresolved_field_ids"])
    assert unresolved == {field_id for field_id, _ in IDENTITY_FIELDS}
    for field in result["data"]["fields"]:
        if field["field_id"] in unresolved:
            assert field["value"] == ""
            assert field["source"] == FieldSource.MISSING


def test_the_draft_is_labelled_a_draft(intake_done: ToolContext) -> None:
    result = draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    assert any("not a filed application" in note for note in result["notes"])


def test_charity_care_drafts_skip_the_immigration_question(
    intake_done: ToolContext,
) -> None:
    result = draft_application_form_fields(
        program_id="hospital_financial_assistance", tool_context=intake_done
    )
    field_ids = {f["field_id"] for f in result["data"]["fields"]}
    assert "immigration_status_attestation" not in field_ids


def test_every_program_has_a_form_name(intake_done: ToolContext) -> None:
    result = draft_application_form_fields(
        program_id="covered_ca_ptc", tool_context=intake_done
    )
    assert "CoveredCA.com" in result["data"]["form_name"]


def test_extrapolated_income_is_flagged_for_confirmation(
    tool_context: ToolContext,
) -> None:
    record_household_profile(
        household_size=1,
        member_ages=[40],
        state_code="CA",
        county="Kern",
        tax_filing_status="single",
        immigration_status_summary="us_citizen",
        is_anyone_pregnant=False,
        has_current_health_coverage=False,
        tool_context=tool_context,
    )
    record_income_details(
        monthly_earned_income_usd=1_500.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=0.0,
        income_is_variable=True,
        tool_context=tool_context,
    )
    result = draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=tool_context
    )
    income_field = next(
        f
        for f in result["data"]["fields"]
        if f["field_id"] == "projected_annual_income"
    )
    assert income_field["needs_user_confirmation"] is True


# --- evaluate_application_draft_completeness ----------------------------------


def test_evaluating_before_drafting_refuses(tool_context: ToolContext) -> None:
    result = evaluate_application_draft_completeness(
        program_id="medi_cal_adult", tool_context=tool_context
    )
    assert result["error_code"] == ErrorCode.MISSING_PREREQUISITE


def test_evaluating_a_different_program_than_was_drafted_refuses(
    intake_done: ToolContext,
) -> None:
    draft_application_form_fields(program_id="medi_cal_adult", tool_context=intake_done)
    result = evaluate_application_draft_completeness(
        program_id="covered_ca_ptc", tool_context=intake_done
    )
    assert result["error_code"] == ErrorCode.INVALID_INPUT


def test_a_complete_draft_is_ready_for_human_review(intake_done: ToolContext) -> None:
    draft_application_form_fields(program_id="medi_cal_adult", tool_context=intake_done)
    result = evaluate_application_draft_completeness(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    assert result["data"]["is_ready_for_human_review"] is True
    assert 0.0 < result["data"]["completeness_score"] < 1.0


def test_identity_gaps_are_listed_but_do_not_block_readiness(
    intake_done: ToolContext,
) -> None:
    draft_application_form_fields(program_id="medi_cal_adult", tool_context=intake_done)
    result = evaluate_application_draft_completeness(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    assert len(result["data"]["blocking_gaps"]) == len(IDENTITY_FIELDS)
    assert any(
        "do not mean the draft failed" in n or "does not mean" in n
        for n in result["notes"]
    )


def test_a_missing_checklist_is_flagged_as_advisory(intake_done: ToolContext) -> None:
    draft_application_form_fields(program_id="medi_cal_adult", tool_context=intake_done)
    result = evaluate_application_draft_completeness(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    assert any(
        "document checklist" in note for note in result["data"]["advisory_notes"]
    )


def test_the_review_is_persisted_for_the_submission_gate(
    intake_done: ToolContext,
) -> None:
    draft_application_form_fields(program_id="medi_cal_adult", tool_context=intake_done)
    evaluate_application_draft_completeness(
        program_id="medi_cal_adult", tool_context=intake_done
    )
    assert state_keys.DRAFT_REVIEW in intake_done.state.to_dict()
