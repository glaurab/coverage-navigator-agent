"""Payload models for FPL arithmetic and program screening."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from app.data.programs import ProgramId

SCREENING_DISCLAIMER = (
    "This is a screening estimate, not an eligibility decision. Only Medi-Cal, "
    "Covered California, or the hospital itself can decide an application. Income "
    "counted by the agency may differ from what was entered here."
)


class FindingStatus(StrEnum):
    """How confident the screener is, in the only three flavours that matter."""

    LIKELY_ELIGIBLE = "likely_eligible"
    LIKELY_INELIGIBLE = "likely_ineligible"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    """Used whenever the rules run out -- non-MAGI Medi-Cal for people 65 and
    over, county-specific programmes, disputed income. Never guess instead."""


class FplAssessment(BaseModel):
    """Income expressed as a percentage of the poverty line, with provenance."""

    model_config = ConfigDict(extra="forbid")

    household_size: int
    state_code: str
    region: str
    basis: str = Field(
        description="Which program family the guideline year was chosen for."
    )
    coverage_year: int
    guideline_year: int
    guideline_effective_from: str
    annual_income_usd: float
    poverty_line_100_percent_usd: int
    fpl_percentage: float
    citation: str
    source_url: str


class ProgramFinding(BaseModel):
    """One program's screening result for one household or household member."""

    model_config = ConfigDict(extra="forbid")

    program_id: ProgramId
    program_label: str
    status: FindingStatus
    applies_to: str = Field(
        description="Who this finding covers, e.g. 'the whole household' or 'the 7-year-old'."
    )
    threshold_summary: str = Field(
        description="The rule applied, stated so the user can check it, e.g. 'at or below 138% FPL'."
    )
    rationale: str
    citation: str
    next_step: str


class EligibilityFindings(BaseModel):
    """The full set of findings from one screening tool."""

    model_config = ConfigDict(extra="forbid")

    state_code: str
    coverage_year: int
    fpl_percentage: float
    findings: list[ProgramFinding]
    disclaimer: str = SCREENING_DISCLAIMER
