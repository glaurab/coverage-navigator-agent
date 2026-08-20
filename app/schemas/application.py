"""Payload models for the document checklist, draft, review, and submission."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from app.data.programs import ProgramId


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class DocumentItem(BaseModel):
    """One thing the applicant has to produce."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    label: str
    why_needed: str
    is_required: bool
    accepted_alternatives: list[str] = Field(default_factory=list)


class DocumentChecklist(BaseModel):
    model_config = ConfigDict(extra="forbid")

    program_ids: list[ProgramId]
    items: list[DocumentItem]
    notes: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=_now_iso)


class FieldSource(StrEnum):
    """Where a drafted value came from. ``INFERRED`` and ``MISSING`` both mean
    a human must look before anything is filed."""

    HOUSEHOLD_PROFILE = "household_profile"
    INCOME_DETAILS = "income_details"
    ELIGIBILITY_FINDINGS = "eligibility_findings"
    INFERRED = "inferred"
    MISSING = "missing"


class ApplicationField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_id: str
    label: str
    value: str
    source: FieldSource
    needs_user_confirmation: bool


class ApplicationDraft(BaseModel):
    """A draft, never a filing. Nothing here reaches an agency without HITL."""

    model_config = ConfigDict(extra="forbid")

    program_id: ProgramId
    form_name: str
    fields: list[ApplicationField]
    unresolved_field_ids: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=_now_iso)


class DraftReview(BaseModel):
    """The critic's verdict, consumed by the review loop's exit condition."""

    model_config = ConfigDict(extra="forbid")

    program_id: ProgramId
    is_ready_for_human_review: bool
    completeness_score: float = Field(ge=0.0, le=1.0)
    blocking_gaps: list[str] = Field(default_factory=list)
    advisory_notes: list[str] = Field(default_factory=list)


class SubmissionReceipt(BaseModel):
    """Proof of what was handed off, and to whom."""

    model_config = ConfigDict(extra="forbid")

    program_id: ProgramId
    package_reference: str
    channel: str
    submitted_at: str = Field(default_factory=_now_iso)
    confirmed_by_human: bool
    package_digest: str = Field(
        default="",
        description=(
            "Short fingerprint of the exact draft and review that were approved. "
            "The receipt records which package the human said yes to, not merely "
            "that they said yes."
        ),
    )
    next_steps: list[str] = Field(default_factory=list)


class EscalationUrgency(StrEnum):
    ROUTINE = "routine"
    TIME_SENSITIVE = "time_sensitive"
    URGENT = "urgent"


class EscalationReason(StrEnum):
    """Why a human is needed. Every value maps to a documented handoff path."""

    OUT_OF_SCOPE_STATE = "out_of_scope_state"
    NON_MAGI_PATHWAY = "non_magi_pathway"
    COMPLEX_IMMIGRATION_QUESTION = "complex_immigration_question"
    DISPUTED_OR_DENIED_DETERMINATION = "disputed_or_denied_determination"
    URGENT_MEDICAL_NEED = "urgent_medical_need"
    USER_REQUESTED_HUMAN = "user_requested_human"
    AGENT_UNCERTAIN = "agent_uncertain"


class EscalationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: EscalationReason
    urgency: EscalationUrgency
    summary_for_navigator: str
    contact_options: list[str]
    created_at: str = Field(default_factory=_now_iso)
