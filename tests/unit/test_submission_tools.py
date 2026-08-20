"""The human-in-the-loop gate and the handoff tool.

The submission tests exist to make one property hard to break by accident: the
package cannot leave the conversation unless a human said yes *to it*.

The second half of that sentence is the part these tests work hardest on. A gate
that only checks ``confirmed`` is a gate on the word yes, not on the thing it was
said about, and the interval between the question and the answer is a whole
conversation long: the model can redraft, a tool can be called again, and an
injected instruction has time to work. So every approval is checked against a
fingerprint of the draft and review that were described when the question was
asked, and an approval that does not match is not treated as an approval.
"""

from __future__ import annotations

import pytest
from google.adk.tools import ToolContext
from google.adk.tools.tool_confirmation import ToolConfirmation

from app.config import state_keys
from app.schemas.common import ErrorCode
from app.tools.application import (
    draft_application_form_fields,
    evaluate_application_draft_completeness,
)
from app.tools.intake import record_household_profile, record_income_details
from app.tools.submission import (
    DIGEST_LENGTH,
    _package_digest,
    escalate_to_human_navigator,
    submit_benefit_application_package,
)


@pytest.fixture
def reviewed_draft(tool_context: ToolContext) -> ToolContext:
    record_household_profile(
        household_size=2,
        member_ages=[29, 4],
        state_code="CA",
        county="Alameda",
        tax_filing_status="head_of_household",
        immigration_status_summary="us_citizen",
        is_anyone_pregnant=False,
        has_current_health_coverage=False,
        tool_context=tool_context,
    )
    record_income_details(
        monthly_earned_income_usd=1_600.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=19_200.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=tool_context
    )
    evaluate_application_draft_completeness(
        program_id="medi_cal_adult", tool_context=tool_context
    )
    return tool_context


def _submit(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {"program_id": "medi_cal_adult", "applicant_instruction_notes": ""}
    kwargs.update(overrides)
    return submit_benefit_application_package(tool_context=tool_context, **kwargs)


def _approved(tool_context: ToolContext, **overrides) -> dict:
    """Walk the real path: the tool asks, the human says yes, the tool runs.

    Setting ``confirmed=True`` and calling once skips the question, and skipping
    the question is now a distinct case with its own test -- an approval with no
    recorded question behind it is not honoured."""
    _submit(tool_context, **overrides)
    tool_context.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    return _submit(tool_context, **overrides)


def test_the_first_call_asks_for_confirmation_and_hands_over_nothing(
    reviewed_draft: ToolContext,
) -> None:
    result = _submit(reviewed_draft)
    assert result["error_code"] == ErrorCode.CONFIRMATION_REQUIRED
    assert state_keys.SUBMISSION_RECEIPT not in reviewed_draft.state.to_dict()


def test_the_confirmation_request_reaches_adk(reviewed_draft: ToolContext) -> None:
    _submit(reviewed_draft)
    requested = reviewed_draft._event_actions.requested_tool_confirmations
    assert requested["test-function-call-id"].hint


def test_the_confirmation_hint_says_what_will_be_shared_and_what_will_not(
    reviewed_draft: ToolContext,
) -> None:
    hint = _submit(reviewed_draft)["human_message"]
    assert "income" in hint
    assert "Nothing is sent to Medi-Cal" in hint
    assert "you can say" in hint


def test_an_unconfirmed_confirmation_object_still_blocks(
    reviewed_draft: ToolContext,
) -> None:
    reviewed_draft.tool_confirmation = ToolConfirmation(hint="x", confirmed=False)
    assert _submit(reviewed_draft)["error_code"] == ErrorCode.CONFIRMATION_REQUIRED


def test_a_confirmed_call_produces_a_receipt(reviewed_draft: ToolContext) -> None:
    result = _approved(reviewed_draft)
    assert result["status"] == "success"
    assert result["data"]["package_reference"].startswith("cnav-")
    assert result["data"]["confirmed_by_human"] is True
    assert reviewed_draft.state[state_keys.SUBMISSION_RECEIPT]["channel"]


def test_the_receipt_never_claims_the_application_was_filed(
    reviewed_draft: ToolContext,
) -> None:
    result = _approved(reviewed_draft)
    assert any("Nothing has been filed" in note for note in result["notes"])
    assert any("navigator reviews" in step for step in result["data"]["next_steps"])


def test_notes_for_the_navigator_are_carried_across(
    reviewed_draft: ToolContext,
) -> None:
    result = _approved(
        reviewed_draft, applicant_instruction_notes="Hearing due 15 September."
    )
    assert any("15 September" in step for step in result["data"]["next_steps"])


# --- The approval is bound to the package it approved -------------------------


def test_an_approval_with_no_question_behind_it_is_not_an_approval(
    reviewed_draft: ToolContext,
) -> None:
    """A ``confirmed`` flag that no recorded question corresponds to is not
    evidence a person saw anything. The tool asks, properly, instead."""
    reviewed_draft.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    result = _submit(reviewed_draft)
    assert result["error_code"] == ErrorCode.CONFIRMATION_REQUIRED
    assert state_keys.SUBMISSION_RECEIPT not in reviewed_draft.state.to_dict()


def test_the_question_names_the_package_it_is_about(
    reviewed_draft: ToolContext,
) -> None:
    """The fingerprint is in the hint, so what the person is agreeing to is on
    screen and can be read back over the phone."""
    hint = _submit(reviewed_draft)["human_message"]
    digest = reviewed_draft.state[state_keys.SUBMISSION_APPROVAL_DIGEST]
    assert len(digest) == DIGEST_LENGTH
    assert digest in hint


def test_a_package_that_changed_after_approval_is_asked_about_again(
    reviewed_draft: ToolContext,
) -> None:
    """The attack this closes, and the accident too.

    The draft lives in session state and the model can rewrite it while the
    confirmation prompt is on screen. Without the binding, the yes the person
    gave to one package would carry a different one out of the conversation.
    """
    _submit(reviewed_draft)
    approved_digest = reviewed_draft.state[state_keys.SUBMISSION_APPROVAL_DIGEST]

    draft = dict(reviewed_draft.state[state_keys.APPLICATION_DRAFT])
    draft["form_name"] = "a different form entirely"
    reviewed_draft.state[state_keys.APPLICATION_DRAFT] = draft

    reviewed_draft.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    result = _submit(reviewed_draft)

    assert result["error_code"] == ErrorCode.CONFIRMATION_REQUIRED
    assert state_keys.SUBMISSION_RECEIPT not in reviewed_draft.state.to_dict()
    assert "changed after you approved it" in result["human_message"]
    assert (
        reviewed_draft.state[state_keys.SUBMISSION_APPROVAL_DIGEST] != approved_digest
    )


def test_the_second_question_is_about_the_package_that_now_exists(
    reviewed_draft: ToolContext,
) -> None:
    """Re-asking is only useful if the new question is answerable: approving it
    must hand over the changed package, not deadlock."""
    _submit(reviewed_draft)
    draft = dict(reviewed_draft.state[state_keys.APPLICATION_DRAFT])
    draft["unresolved_field_ids"] = [*draft["unresolved_field_ids"], "county"]
    reviewed_draft.state[state_keys.APPLICATION_DRAFT] = draft

    reviewed_draft.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    _submit(reviewed_draft)  # re-asks about the changed package
    result = _submit(reviewed_draft)  # the person says yes to that one

    assert result["status"] == "success"


def test_the_receipt_records_which_package_was_approved(
    reviewed_draft: ToolContext,
) -> None:
    """ "A human confirmed" is not a useful record on its own. The receipt has to
    say what they confirmed, or a dispute two months later has nothing to check."""
    _submit(reviewed_draft)
    digest = reviewed_draft.state[state_keys.SUBMISSION_APPROVAL_DIGEST]
    reviewed_draft.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    result = _submit(reviewed_draft)
    assert result["data"]["package_digest"] == digest


def test_an_approval_is_spent_when_it_is_used(reviewed_draft: ToolContext) -> None:
    """Otherwise the first yes is a standing permission for the rest of the
    session, and the second handover happens without anyone being asked."""
    _approved(reviewed_draft)
    assert reviewed_draft.state[state_keys.SUBMISSION_APPROVAL_DIGEST] == ""

    second = _submit(reviewed_draft)
    assert second["error_code"] == ErrorCode.CONFIRMATION_REQUIRED


def test_the_review_is_part_of_the_fingerprint() -> None:
    """A byte-identical draft that has since failed its completeness check is
    not the package the person approved -- they were told it had been reviewed."""
    draft = {"program_id": "medi_cal_adult", "fields": [{"id": "county"}]}
    passed = _package_digest("medi_cal_adult", draft, {"is_complete": True})
    failed = _package_digest("medi_cal_adult", draft, {"is_complete": False})
    assert passed != failed


def test_the_fingerprint_does_not_depend_on_dictionary_order() -> None:
    """Session state round-trips through JSON, and a fingerprint that changed
    with key order would re-ask on every approval and train people to ignore it."""
    review = {"is_complete": True}
    first = _package_digest("medi_cal_adult", {"a": 1, "b": 2}, review)
    second = _package_digest("medi_cal_adult", {"b": 2, "a": 1}, review)
    assert first == second


def test_submitting_without_a_draft_refuses(tool_context: ToolContext) -> None:
    tool_context.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    result = _submit(tool_context)
    assert result["error_code"] == ErrorCode.MISSING_PREREQUISITE


def test_submitting_an_unreviewed_draft_refuses(tool_context: ToolContext) -> None:
    record_household_profile(
        household_size=1,
        member_ages=[30],
        state_code="CA",
        county="Yolo",
        tax_filing_status="single",
        immigration_status_summary="us_citizen",
        is_anyone_pregnant=False,
        has_current_health_coverage=False,
        tool_context=tool_context,
    )
    record_income_details(
        monthly_earned_income_usd=1_000.0,
        monthly_unearned_income_usd=0.0,
        monthly_pre_tax_deductions_usd=0.0,
        reported_annual_income_usd=12_000.0,
        income_is_variable=False,
        tool_context=tool_context,
    )
    draft_application_form_fields(
        program_id="medi_cal_adult", tool_context=tool_context
    )
    tool_context.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    result = _submit(tool_context)
    assert result["error_code"] == ErrorCode.MISSING_PREREQUISITE
    assert "evaluate_application_draft_completeness" in result["remediation"]


def test_submitting_a_program_that_was_not_drafted_refuses(
    reviewed_draft: ToolContext,
) -> None:
    reviewed_draft.tool_confirmation = ToolConfirmation(hint="x", confirmed=True)
    result = _submit(reviewed_draft, program_id="covered_ca_ptc")
    assert result["error_code"] == ErrorCode.INVALID_INPUT


# --- escalate_to_human_navigator ---------------------------------------------


def _escalate(tool_context: ToolContext, **overrides) -> dict:
    kwargs = {
        "reason": "user_requested_human",
        "urgency": "routine",
        "summary_for_navigator": "Household of three in Fresno, screened for Medi-Cal.",
    }
    kwargs.update(overrides)
    return escalate_to_human_navigator(tool_context=tool_context, **kwargs)


def test_every_escalation_reason_has_real_contact_options(
    tool_context: ToolContext,
) -> None:
    reasons = [
        "out_of_scope_state",
        "non_magi_pathway",
        "complex_immigration_question",
        "disputed_or_denied_determination",
        "urgent_medical_need",
        "user_requested_human",
        "agent_uncertain",
    ]
    for reason in reasons:
        result = _escalate(tool_context, reason=reason)
        assert result["status"] == "success", reason
        assert result["data"]["contact_options"], reason


def test_an_urgent_medical_need_leads_with_care_not_coverage(
    tool_context: ToolContext,
) -> None:
    result = _escalate(tool_context, reason="urgent_medical_need", urgency="urgent")
    assert "Coverage questions come after care" in result["notes"][0]
    assert any("911" in option for option in result["data"]["contact_options"])


def test_an_unknown_reason_is_an_invalid_input(tool_context: ToolContext) -> None:
    assert (
        _escalate(tool_context, reason="vibes")["error_code"] == ErrorCode.INVALID_INPUT
    )


def test_escalations_accumulate_rather_than_overwrite(
    tool_context: ToolContext,
) -> None:
    _escalate(tool_context)
    _escalate(tool_context, reason="agent_uncertain")
    assert len(tool_context.state[state_keys.ESCALATIONS]) == 2


def test_escalating_does_not_cut_the_conversation_short(
    tool_context: ToolContext,
) -> None:
    """actions.escalate would end the invocation, which can swallow the very
    message carrying the phone numbers."""
    _escalate(tool_context)
    assert tool_context.actions.escalate is not True
