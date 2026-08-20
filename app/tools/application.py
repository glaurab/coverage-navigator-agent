"""Application tools: what to gather, what the form says, and what is missing.

The drafter deliberately leaves identity fields blank. Everything derivable
from what the household already told us is filled in and attributed to its
source; name, date of birth, address, phone and Social Security number are
emitted as gaps for the person to enter directly on the real form. That keeps
the most sensitive identifiers out of session state, logs and traces without
losing any of the value of the draft.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from app.config import state_keys
from app.data.documents import DOCUMENT_CATALOGUE
from app.data.programs import ImmigrationStatus, ProgramId
from app.schemas.application import (
    ApplicationDraft,
    ApplicationField,
    DocumentChecklist,
    DocumentItem,
    DraftReview,
    FieldSource,
)
from app.schemas.common import ErrorCode, fail, succeed
from app.tools.guardrails import guided_tool

FORM_NAMES: dict[ProgramId, str] = {
    ProgramId.MEDI_CAL_ADULT: "Single Streamlined Application for Health Coverage (BenefitsCal / Covered California)",
    ProgramId.MEDI_CAL_CHILD: "Single Streamlined Application for Health Coverage (BenefitsCal / Covered California)",
    ProgramId.MEDI_CAL_PREGNANCY: "Single Streamlined Application for Health Coverage (BenefitsCal / Covered California)",
    ProgramId.MEDI_CAL_NON_MAGI: "Medi-Cal application for Aged, Blind and Disabled programs (county office)",
    ProgramId.MCAP: "Medi-Cal Access Program application (mcap.dhcs.ca.gov)",
    ProgramId.COVERED_CA_PTC: "Covered California application for health coverage (CoveredCA.com)",
    ProgramId.CA_STATE_PREMIUM_SUBSIDY: "Covered California application for health coverage (CoveredCA.com)",
    ProgramId.HOSPITAL_FINANCIAL_ASSISTANCE: "Hospital charity care and discount payment application (hospital-specific, Health & Safety Code 127405)",
}

IDENTITY_FIELDS: tuple[tuple[str, str], ...] = (
    ("applicant_full_name", "Full legal name of the main applicant"),
    ("applicant_date_of_birth", "Date of birth of the main applicant"),
    ("mailing_address", "Mailing address including city and ZIP code"),
    (
        "contact_phone_or_email",
        "Phone number or email address for the agency to reach you",
    ),
    ("social_security_number", "Social Security number, if the applicant has one"),
)


@guided_tool
def build_required_document_checklist(
    program_ids: list[str],
    immigration_status_summary: str,
    has_earned_income: bool,
    has_self_employment_income: bool,
    has_unearned_income: bool,
    is_anyone_pregnant: bool,
    has_employer_coverage_offer: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """List exactly the documents this household needs, and no more.

    Ask only for what the selected programs actually require. A generic list is
    a common reason people abandon an application, and several items are
    conditional: immigration documents are needed for Covered California but not
    for Medi-Cal, and a Social Security number is never required from household
    members who are not themselves applying.

    Args:
        program_ids: The programs being applied for. Valid values are
            "medi_cal_adult", "medi_cal_child", "medi_cal_pregnancy",
            "medi_cal_non_magi", "mcap", "covered_ca_ptc",
            "ca_state_premium_subsidy", "hospital_financial_assistance".
        immigration_status_summary: One of "us_citizen", "lawfully_present",
            "undocumented", "unsure".
        has_earned_income: Whether anyone in the household has wages or salary.
        has_self_employment_income: Whether anyone is self-employed or does gig work.
        has_unearned_income: Whether anyone receives Social Security, unemployment,
            a pension or other unearned income.
        is_anyone_pregnant: Whether anyone in the household is pregnant.
        has_employer_coverage_offer: Whether anyone has been offered job-based coverage.

    Returns:
        A result envelope whose data is the checklist, each item explaining why it
        is needed and what alternatives are accepted.
    """
    if not program_ids:
        return fail(
            ErrorCode.MISSING_PREREQUISITE,
            "No programs were selected, so there is nothing to build a checklist for.",
            "Run the screening tools first, then pass the programs the household screened "
            "as likely eligible for.",
        )

    selected = {ProgramId(pid) for pid in program_ids}
    status = ImmigrationStatus(immigration_status_summary)
    claims_lawful_presence = status in (
        ImmigrationStatus.LAWFULLY_PRESENT,
        ImmigrationStatus.UNSURE,
    )

    items: list[DocumentItem] = []
    for spec in DOCUMENT_CATALOGUE:
        if not spec.programs & selected:
            continue
        if spec.requires_earned_income and not has_earned_income:
            continue
        if spec.requires_self_employment and not has_self_employment_income:
            continue
        if spec.requires_unearned_income and not has_unearned_income:
            continue
        if spec.requires_pregnancy and not is_anyone_pregnant:
            continue
        if spec.requires_lawful_presence_claim and not claims_lawful_presence:
            continue
        if spec.requires_employer_offer and not has_employer_coverage_offer:
            continue
        items.append(
            DocumentItem(
                document_id=spec.document_id,
                label=spec.label,
                why_needed=spec.why_needed,
                is_required=spec.is_required,
                accepted_alternatives=list(spec.accepted_alternatives),
            )
        )

    notes = [
        "Missing a document is not a reason to delay: an application can be filed first "
        "and proof supplied afterwards, and the agency will send a written request with "
        "a deadline.",
    ]
    if status is ImmigrationStatus.UNDOCUMENTED:
        notes.append(
            "No immigration document is on this list. California's full-scope Medi-Cal "
            "does not require lawfully present status, and applying does not affect a "
            "public charge determination."
        )
    if ProgramId.HOSPITAL_FINANCIAL_ASSISTANCE in selected:
        notes.append(
            "The hospital must give the applicant its financial assistance policy and "
            "application on request, and may not require a Medi-Cal or Medicare "
            "application first."
        )

    checklist = DocumentChecklist(
        program_ids=sorted(selected, key=lambda p: p.value),
        items=items,
        notes=notes,
    )
    tool_context.state[state_keys.DOCUMENT_CHECKLIST] = checklist.model_dump(
        mode="json"
    )
    return succeed(checklist, notes=notes)


@guided_tool
def draft_application_form_fields(
    program_id: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Draft the answerable parts of an application form from what is on file.

    Uses the household profile and income already recorded in this session, so
    record_household_profile and record_income_details must have run first.
    Identity fields such as name, date of birth, address and Social Security
    number are intentionally left blank for the applicant to enter on the real
    form; they are returned as unresolved fields, not guessed.

    Args:
        program_id: The program to draft for. Valid values are "medi_cal_adult",
            "medi_cal_child", "medi_cal_pregnancy", "medi_cal_non_magi", "mcap",
            "covered_ca_ptc", "ca_state_premium_subsidy",
            "hospital_financial_assistance".

    Returns:
        A result envelope whose data is the draft: each field carries the source
        it came from and whether the applicant still has to confirm it.
    """
    program = ProgramId(program_id)
    profile = tool_context.state.get(state_keys.HOUSEHOLD_PROFILE)
    income = tool_context.state.get(state_keys.INCOME_DETAILS)

    missing_steps = []
    if not profile:
        missing_steps.append("record_household_profile")
    if not income:
        missing_steps.append("record_income_details")
    if missing_steps:
        return fail(
            ErrorCode.MISSING_PREREQUISITE,
            "The application cannot be drafted yet because the household details are "
            "not on file.",
            f"Call {' and then '.join(missing_steps)} first, then draft again.",
        )

    fields: list[ApplicationField] = [
        ApplicationField(
            field_id="household_size",
            label="Number of people in the tax household",
            value=str(profile["household_size"]),
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="household_member_ages",
            label="Age of each household member",
            value=", ".join(str(age) for age in profile["member_ages"]),
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="state_of_residence",
            label="State of residence",
            value=profile["state_code"],
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="county_of_residence",
            label="County of residence",
            value=profile["county"],
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="tax_filing_status",
            label="Tax filing status",
            value=profile["tax_filing_status"],
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=True,
        ),
        ApplicationField(
            field_id="anyone_pregnant",
            label="Is anyone in the household pregnant?",
            value="yes" if profile["is_anyone_pregnant"] else "no",
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="current_coverage",
            label="Does anyone currently have health coverage?",
            value="yes" if profile["has_current_health_coverage"] else "no",
            source=FieldSource.HOUSEHOLD_PROFILE,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="projected_annual_income",
            label="Projected annual household income for the coverage year",
            value=f"{income['projected_annual_income_usd']:.2f} USD",
            source=FieldSource.INCOME_DETAILS,
            needs_user_confirmation=income["basis"] == "monthly_x12",
        ),
        ApplicationField(
            field_id="monthly_earned_income",
            label="Current gross monthly earned income",
            value=f"{income['monthly_earned_income_usd']:.2f} USD",
            source=FieldSource.INCOME_DETAILS,
            needs_user_confirmation=False,
        ),
        ApplicationField(
            field_id="monthly_unearned_income",
            label="Current monthly unearned income",
            value=f"{income['monthly_unearned_income_usd']:.2f} USD",
            source=FieldSource.INCOME_DETAILS,
            needs_user_confirmation=False,
        ),
    ]

    if program not in (
        ProgramId.HOSPITAL_FINANCIAL_ASSISTANCE,
        ProgramId.MEDI_CAL_NON_MAGI,
    ):
        fields.append(
            ApplicationField(
                field_id="immigration_status_attestation",
                label="Immigration status of each person applying",
                value=profile["immigration_status_summary"],
                source=FieldSource.HOUSEHOLD_PROFILE,
                needs_user_confirmation=True,
            )
        )

    fields.extend(
        ApplicationField(
            field_id=field_id,
            label=label,
            value="",
            source=FieldSource.MISSING,
            needs_user_confirmation=True,
        )
        for field_id, label in IDENTITY_FIELDS
    )

    draft = ApplicationDraft(
        program_id=program,
        form_name=FORM_NAMES[program],
        fields=fields,
        unresolved_field_ids=[
            f.field_id for f in fields if f.source is FieldSource.MISSING
        ],
    )
    tool_context.state[state_keys.APPLICATION_DRAFT] = draft.model_dump(mode="json")

    return succeed(
        draft,
        notes=[
            "This is a draft to copy from, not a filed application. Nothing has been sent "
            "to any agency.",
            "Name, date of birth, address, contact details and Social Security number were "
            "left blank on purpose so they are entered directly on the official form.",
        ],
    )


@guided_tool
def evaluate_application_draft_completeness(
    program_id: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Score the current draft and list what still blocks a human review.

    Deterministic counterpart to the reviewer agent: it measures how much of the
    form is filled and flags gaps, so the review loop has an objective exit
    condition rather than relying on the reviewer's mood.

    Args:
        program_id: The program whose draft should be evaluated. Valid values are
            "medi_cal_adult", "medi_cal_child", "medi_cal_pregnancy",
            "medi_cal_non_magi", "mcap", "covered_ca_ptc",
            "ca_state_premium_subsidy", "hospital_financial_assistance".

    Returns:
        A result envelope whose data holds the completeness score, blocking gaps
        and advisory notes.
    """
    program = ProgramId(program_id)
    draft = tool_context.state.get(state_keys.APPLICATION_DRAFT)
    if not draft:
        return fail(
            ErrorCode.MISSING_PREREQUISITE,
            "There is no application draft to evaluate yet.",
            "Call draft_application_form_fields first.",
        )
    if draft["program_id"] != program.value:
        return fail(
            ErrorCode.INVALID_INPUT,
            f"The draft on file is for {draft['program_id']}, not {program.value}.",
            "Either evaluate the program that was drafted, or draft the requested program "
            "first.",
        )

    fields = draft["fields"]
    derivable = [f for f in fields if f["source"] != FieldSource.MISSING.value]
    filled = [f for f in derivable if f["value"].strip()]
    score = round(len(filled) / len(fields), 3) if fields else 0.0

    blocking_gaps = [
        f"{f['label']} is empty and must be completed by the applicant."
        for f in fields
        if f["source"] == FieldSource.MISSING.value
    ]
    advisory_notes = [
        f"{f['label']} was taken from the intake answers and should be confirmed before filing."
        for f in fields
        if f["needs_user_confirmation"] and f["source"] != FieldSource.MISSING.value
    ]

    checklist = tool_context.state.get(state_keys.DOCUMENT_CHECKLIST)
    if not checklist:
        advisory_notes.append(
            "No document checklist has been built for this application yet."
        )

    review = DraftReview(
        program_id=program,
        is_ready_for_human_review=len(filled) == len(derivable) and bool(derivable),
        completeness_score=score,
        blocking_gaps=blocking_gaps,
        advisory_notes=advisory_notes,
    )
    tool_context.state[state_keys.DRAFT_REVIEW] = review.model_dump(mode="json")

    return succeed(
        review,
        notes=[
            "Identity fields always count as gaps; they are for the applicant to fill in "
            "on the official form, and their presence here does not mean the draft failed.",
        ],
    )
