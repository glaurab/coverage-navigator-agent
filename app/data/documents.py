"""The document catalogue behind ``build_required_document_checklist``.

Kept as data rather than prose in a prompt so the checklist is identical every
run and so a change to what an agency asks for is a one-line diff with a
citation, not a prompt rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.data.programs import ProgramId

MEDI_CAL_PROGRAMS = frozenset(
    {
        ProgramId.MEDI_CAL_ADULT,
        ProgramId.MEDI_CAL_CHILD,
        ProgramId.MEDI_CAL_PREGNANCY,
        ProgramId.MEDI_CAL_NON_MAGI,
        ProgramId.MCAP,
    }
)
MARKETPLACE_PROGRAMS = frozenset(
    {ProgramId.COVERED_CA_PTC, ProgramId.CA_STATE_PREMIUM_SUBSIDY}
)


@dataclass(frozen=True, slots=True)
class DocumentSpec:
    """A document, plus the conditions under which it is actually needed."""

    document_id: str
    label: str
    why_needed: str
    is_required: bool
    programs: frozenset[ProgramId]
    accepted_alternatives: tuple[str, ...] = ()
    requires_earned_income: bool = False
    requires_self_employment: bool = False
    requires_unearned_income: bool = False
    requires_pregnancy: bool = False
    requires_lawful_presence_claim: bool = False
    requires_employer_offer: bool = False
    tags: tuple[str, ...] = field(default=())


_ALL_PROGRAMS = frozenset(ProgramId)

DOCUMENT_CATALOGUE: tuple[DocumentSpec, ...] = (
    DocumentSpec(
        document_id="photo_id",
        label="Photo identification for the main applicant",
        why_needed="Confirms identity on the application.",
        is_required=True,
        programs=_ALL_PROGRAMS,
        accepted_alternatives=(
            "California driver licence or state ID",
            "Passport",
            "Consular ID card",
            "School or work photo ID",
        ),
    ),
    DocumentSpec(
        document_id="ssn",
        label="Social Security number for each person applying who has one",
        why_needed=(
            "Used to verify income and citizenship electronically. People without an SSN "
            "can still apply, and household members who are not applying are never "
            "required to give one."
        ),
        is_required=False,
        programs=MEDI_CAL_PROGRAMS | MARKETPLACE_PROGRAMS,
    ),
    DocumentSpec(
        document_id="ca_residency",
        label="Proof of California residency",
        why_needed="Both Medi-Cal and Covered California require California residence.",
        is_required=True,
        programs=MEDI_CAL_PROGRAMS | MARKETPLACE_PROGRAMS,
        accepted_alternatives=(
            "Utility bill in the applicant's name",
            "Lease or rental agreement",
            "Recent postmarked mail",
            "Letter from a shelter or a person the applicant lives with",
        ),
    ),
    DocumentSpec(
        document_id="pay_stubs",
        label="Pay stubs covering the last 30 days for every working household member",
        why_needed="Primary evidence of earned income.",
        is_required=True,
        programs=_ALL_PROGRAMS,
        requires_earned_income=True,
        accepted_alternatives=(
            "Employer letter stating gross pay and hours",
            "Most recent federal tax return",
        ),
    ),
    DocumentSpec(
        document_id="self_employment_records",
        label="Self-employment income and expense records",
        why_needed="Self-employment income is counted net of deductible business expenses.",
        is_required=True,
        programs=_ALL_PROGRAMS,
        requires_self_employment=True,
        accepted_alternatives=(
            "Schedule C from the most recent tax return",
            "A profit-and-loss ledger for the last three months",
            "Bank statements plus a written expense summary",
        ),
    ),
    DocumentSpec(
        document_id="unearned_income_proof",
        label="Award or benefit letters for unearned income",
        why_needed="Documents Social Security, unemployment, pension and similar income.",
        is_required=True,
        programs=_ALL_PROGRAMS,
        requires_unearned_income=True,
        accepted_alternatives=(
            "Social Security award letter",
            "EDD unemployment award notice",
            "Pension or annuity statement",
        ),
    ),
    DocumentSpec(
        document_id="pregnancy_proof",
        label="Statement of pregnancy from a health care provider",
        why_needed="Establishes the pregnancy pathway and its higher income limit.",
        is_required=True,
        programs=MEDI_CAL_PROGRAMS,
        requires_pregnancy=True,
        accepted_alternatives=(
            "A self-attestation of pregnancy is accepted in most cases",
        ),
    ),
    DocumentSpec(
        document_id="immigration_documents",
        label="Immigration document showing lawfully present status",
        why_needed=(
            "Required only for Covered California and premium tax credits, which are "
            "limited to lawfully present people. Medi-Cal in California does not require it."
        ),
        is_required=True,
        programs=MARKETPLACE_PROGRAMS,
        requires_lawful_presence_claim=True,
        accepted_alternatives=(
            "Permanent resident card",
            "Employment authorisation document",
            "Arrival/departure record (I-94)",
        ),
    ),
    DocumentSpec(
        document_id="employer_coverage_tool",
        label="Completed Employer Coverage Tool for any job-based offer",
        why_needed=(
            "Covered California must know the cost of the cheapest self-only employer plan "
            "to decide whether a premium tax credit is allowed."
        ),
        is_required=True,
        programs=MARKETPLACE_PROGRAMS,
        requires_employer_offer=True,
    ),
    DocumentSpec(
        document_id="itemised_hospital_bill",
        label="Itemised hospital bill and any collection notices",
        why_needed="Identifies the charges the discount or charity care would apply to.",
        is_required=True,
        programs=frozenset({ProgramId.HOSPITAL_FINANCIAL_ASSISTANCE}),
    ),
    DocumentSpec(
        document_id="hospital_fap_application",
        label="The hospital's own charity care and discount payment application form",
        why_needed=(
            "Each hospital publishes its own form under the Hospital Fair Pricing Act; "
            "the billing office must provide it on request."
        ),
        is_required=True,
        programs=frozenset({ProgramId.HOSPITAL_FINANCIAL_ASSISTANCE}),
    ),
    DocumentSpec(
        document_id="prior_tax_return",
        label="Most recent federal tax return",
        why_needed=(
            "Accepted as proof of income when recent pay stubs are unavailable, and used "
            "to confirm the tax household."
        ),
        is_required=False,
        programs=_ALL_PROGRAMS,
    ),
)
