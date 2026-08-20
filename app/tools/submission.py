"""The two tools that reach outside the conversation.

``submit_benefit_application_package`` is the only irreversible action in the
agent, so it is gated on an explicit human confirmation: the first call returns
``CONFIRMATION_REQUIRED`` and asks ADK to pause the invocation, and only a
resumed call carrying a confirmed :class:`ToolConfirmation` actually hands the
package over.

The approval is bound to the package it approved. When the tool pauses it
records a fingerprint of the draft and the review it just described; when the
answer comes back it fingerprints them again and compares. Without that, "yes"
is a standing permission rather than an answer about one package -- and the gap
between asking and answering is exactly where the package can change. The draft
lives in session state, the model can redraft it while the question is on
screen, and a prompt injection that reaches the drafter has a whole conversation
in which to try. A mismatch is not treated as an attack: the tool asks again,
about the package that now exists, because the honest thing to tell somebody is
that what they approved is not what would be sent.

Note what it does *not* do. It does not file anything with Medi-Cal, Covered
California or a hospital. Filing on someone's behalf is a legal act with real
consequences for them, so the package is queued for a certified human navigator
who reviews it and files it with the applicant. Overstating this would be the
single most harmful thing the agent could do.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from typing import Any

from google.adk.tools import ToolContext

from app.config import state_keys
from app.data.programs import ProgramId
from app.schemas.application import (
    EscalationReason,
    EscalationRecord,
    EscalationUrgency,
    SubmissionReceipt,
)
from app.schemas.common import ErrorCode, fail, succeed
from app.tools.guardrails import guided_tool

logger = logging.getLogger(__name__)

HANDOFF_CHANNEL = "certified_navigator_review_queue"

DIGEST_LENGTH = 12
"""How much of the fingerprint is shown and stored.

Twelve hex characters. This is a change detector between two moments of one
conversation, not a defence against somebody constructing a second draft with a
matching prefix -- they would have to control the draft, and if they control the
draft the hash is not what is protecting the applicant. Short enough to read
back to a person over the phone, which is the property that gets used."""


def _package_digest(program_id: str, draft: Any, review: Any) -> str:
    """Fingerprint the exact package a human is being asked about.

    Covers the draft and the review together. The review is in there because
    approval was given for a package that had passed a completeness check --
    a draft that is byte-identical but has since failed review is not the same
    proposition, and the applicant was told it had been reviewed.

    Args:
        program_id: The program the package is for.
        draft: The application draft as stored in session state.
        review: The completeness review as stored in session state.

    Returns:
        The leading hex characters of a SHA-256 over a canonical rendering.
    """
    canonical = json.dumps(
        {"program_id": program_id, "draft": draft, "review": review},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:DIGEST_LENGTH]


CONTACT_OPTIONS: dict[EscalationReason, list[str]] = {
    EscalationReason.OUT_OF_SCOPE_STATE: [
        "healthcare.gov or 1-800-318-2596 (24/7, 200+ languages)",
        "findahealthcenter.hrsa.gov for a sliding-scale community health centre",
    ],
    EscalationReason.NON_MAGI_PATHWAY: [
        "Your county social services office",
        "HICAP, California's free Medicare counselling programme, at 1-800-434-0222",
    ],
    EscalationReason.COMPLEX_IMMIGRATION_QUESTION: [
        "A Covered California certified enrolment counsellor at CoveredCA.com/find-help",
        "An immigration legal services provider at immigrationlawhelp.org",
    ],
    EscalationReason.DISPUTED_OR_DENIED_DETERMINATION: [
        "Medi-Cal fair hearing request: 1-800-952-5253",
        "Health Consumer Alliance free legal help: 1-888-804-3536",
    ],
    EscalationReason.URGENT_MEDICAL_NEED: [
        "For a medical emergency, call 911 or go to the nearest emergency room; "
        "hospitals must treat and stabilise regardless of ability to pay",
        "Presumptive eligibility for immediate Medi-Cal can be granted the same day by "
        "many clinics and hospitals",
    ],
    EscalationReason.USER_REQUESTED_HUMAN: [
        "Covered California certified enroller directory: CoveredCA.com/find-help",
        "Your county social services office",
    ],
    EscalationReason.AGENT_UNCERTAIN: [
        "Covered California certified enroller directory: CoveredCA.com/find-help",
        "Health Consumer Alliance free legal help: 1-888-804-3536",
    ],
}


def _ask(
    tool_context: ToolContext,
    program_value: str,
    digest: str,
    *,
    changed: bool = False,
) -> dict[str, Any]:
    """Pause the invocation and ask the human about this exact package.

    Records the fingerprint first, so the approval that comes back is checkable
    against what was described here rather than against whatever is in state by
    the time it arrives.

    Args:
        tool_context: The calling tool's context.
        program_value: The program the package is for.
        digest: Fingerprint of the draft and review being asked about.
        changed: True when this is a re-ask because the package moved under an
            approval that had already been given. Said out loud, because a
            second confirmation prompt with no explanation looks like a bug and
            teaches people to click through it.

    Returns:
        A CONFIRMATION_REQUIRED failure envelope.
    """
    tool_context.state[state_keys.SUBMISSION_APPROVAL_DIGEST] = digest
    preamble = (
        "The application changed after you approved it, so I need to ask again. "
        if changed
        else ""
    )
    hint = (
        f"{preamble}Hand the {program_value} application package to a certified "
        "navigator for review and filing? The navigator will see the household size, "
        "ages, county, income figures and coverage answers recorded in this session. "
        "Nothing is sent to Medi-Cal, Covered California or the hospital by this step, "
        "and you can say no and keep working on the draft. "
        f"(Package fingerprint {digest}.)"
    )
    tool_context.request_confirmation(hint=hint)
    return fail(
        ErrorCode.CONFIRMATION_REQUIRED,
        hint,
        "Wait for the user's answer. Do not call this tool again until they have "
        "responded, and do not describe the package as submitted.",
    )


@guided_tool
def submit_benefit_application_package(
    program_id: str,
    applicant_instruction_notes: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Hand the completed draft to a certified human navigator for review and filing.

    This does not file anything with an agency. It places the package in a review
    queue for a certified navigator, who checks it and files it together with the
    applicant. Tell the user this in those terms before calling it.

    The first call pauses and asks the user to confirm; nothing is handed over
    until they do. Only call it once the draft has been reviewed, the applicant
    has seen what it contains, and they have said yes.

    Args:
        program_id: The program whose drafted application should be handed over.
            Valid values are "medi_cal_adult", "medi_cal_child",
            "medi_cal_pregnancy", "medi_cal_non_magi", "mcap", "covered_ca_ptc",
            "ca_state_premium_subsidy", "hospital_financial_assistance".
        applicant_instruction_notes: Anything the navigator needs to know that is
            not in the draft, such as a deadline, a preferred contact time, or a
            document the applicant cannot obtain. Pass an empty string if none.

    Returns:
        A result envelope: a receipt once a human has confirmed, or a failure with
        error_code CONFIRMATION_REQUIRED while waiting for them.
    """
    program = ProgramId(program_id)
    draft = tool_context.state.get(state_keys.APPLICATION_DRAFT)
    if not draft:
        return fail(
            ErrorCode.MISSING_PREREQUISITE,
            "There is no application draft to hand over.",
            "Call draft_application_form_fields, then have the draft reviewed, then try again.",
        )
    if draft["program_id"] != program.value:
        return fail(
            ErrorCode.INVALID_INPUT,
            f"The draft on file is for {draft['program_id']}, not {program.value}.",
            "Draft the requested program before handing anything over.",
        )

    review = tool_context.state.get(state_keys.DRAFT_REVIEW)
    if not review:
        return fail(
            ErrorCode.MISSING_PREREQUISITE,
            "This draft has not been reviewed for completeness yet.",
            "Call evaluate_application_draft_completeness first and resolve what it flags.",
        )

    digest = _package_digest(program.value, draft, review)
    confirmation = tool_context.tool_confirmation
    approved_digest = tool_context.state.get(state_keys.SUBMISSION_APPROVAL_DIGEST)

    if confirmation is None or not confirmation.confirmed:
        return _ask(tool_context, program.value, digest)

    if approved_digest != digest:
        # The approval on file is for a different package than the one now in
        # state. Ask again rather than refuse: the person still wants to apply,
        # and the only thing wrong is that they have not seen this version.
        logger.warning(
            "submission approval did not match the package on file "
            "(approved=%s, current=%s); re-asking",
            approved_digest or "none",
            digest,
        )
        return _ask(
            tool_context,
            program.value,
            digest,
            changed=True,
        )

    receipt = SubmissionReceipt(
        program_id=program,
        package_reference=f"cnav-{uuid.uuid4().hex[:12]}",
        channel=HANDOFF_CHANNEL,
        confirmed_by_human=True,
        package_digest=digest,
        next_steps=[
            "A certified navigator reviews the package, usually within two business days.",
            "They will contact the applicant to fill in name, date of birth, address and "
            "Social Security number, which were deliberately left blank.",
            "The applicant, not the navigator, files the application; the navigator sits "
            "with them while they do it.",
            "Keep the package reference to quote when following up.",
        ],
    )
    if applicant_instruction_notes.strip():
        receipt.next_steps.append(
            f"Note passed to the navigator: {applicant_instruction_notes.strip()}"
        )

    tool_context.state[state_keys.SUBMISSION_RECEIPT] = receipt.model_dump(mode="json")
    # Spend the approval. It was an answer about one package that has now been
    # handed over; leaving it on file would let a second call ride on it.
    tool_context.state[state_keys.SUBMISSION_APPROVAL_DIGEST] = ""
    logger.info(
        "Application package %s queued for navigator review (program=%s, digest=%s)",
        receipt.package_reference,
        program.value,
        digest,
    )
    return succeed(
        receipt,
        notes=[
            "Nothing has been filed with any agency. A human navigator reviews the package "
            "and files it together with the applicant.",
        ],
    )


@guided_tool
def escalate_to_human_navigator(
    reason: str,
    urgency: str,
    summary_for_navigator: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Hand the conversation to a human and give the user real contact options.

    Call this whenever the rules run out rather than guessing: a state outside
    California, someone 65 or over who needs non-MAGI Medi-Cal, an immigration
    question that affects eligibility, a denial the user wants to appeal, an
    urgent medical need, or simply because they asked for a person.

    Args:
        reason: Why a human is needed. One of "out_of_scope_state",
            "non_magi_pathway", "complex_immigration_question",
            "disputed_or_denied_determination", "urgent_medical_need",
            "user_requested_human", "agent_uncertain".
        urgency: One of "routine", "time_sensitive", "urgent".
        summary_for_navigator: Two or three sentences a navigator can read cold:
            what the household needs, what has been established so far, and what
            is blocking progress. Do not include names or contact details.

    Returns:
        A result envelope whose data holds the escalation record and the contact
        options to read out to the user.
    """
    escalation_reason = EscalationReason(reason)
    record = EscalationRecord(
        reason=escalation_reason,
        urgency=EscalationUrgency(urgency),
        summary_for_navigator=summary_for_navigator,
        contact_options=CONTACT_OPTIONS[escalation_reason],
    )

    # Deliberately not setting tool_context.actions.escalate: on the root agent
    # that ends the invocation, which can cut off the very message that gives the
    # user these phone numbers. Handing off is a thing we say, not a control-flow
    # signal.
    existing = list(tool_context.state.get(state_keys.ESCALATIONS) or [])
    existing.append(record.model_dump(mode="json"))
    tool_context.state[state_keys.ESCALATIONS] = existing

    notes = [
        "Read the contact options out in full, including phone numbers. A referral the "
        "user cannot act on is not a referral.",
    ]
    if escalation_reason is EscalationReason.URGENT_MEDICAL_NEED:
        notes.insert(
            0,
            "Lead with the emergency guidance. Coverage questions come after care.",
        )

    return succeed(record, notes=notes)
