"""Payload models for the intake stage.

These are strict: ``extra="forbid"`` plus real bounds. The point is not
ceremony -- an off-by-one household size or a monthly figure recorded as annual
moves a family across the Medi-Cal line, so the schema is the first place that
error can be caught.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.data.fpl import MAX_HOUSEHOLD_SIZE
from app.data.programs import ImmigrationStatus, TaxFilingStatus

MAX_REASONABLE_AGE = 120


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class HouseholdProfile(BaseModel):
    """Who is in the household, where they live, and what coverage they have."""

    model_config = ConfigDict(extra="forbid")

    household_size: int = Field(ge=1, le=MAX_HOUSEHOLD_SIZE)
    member_ages: list[int] = Field(min_length=1)
    state_code: str = Field(min_length=2, max_length=2)
    county: str = Field(min_length=1, max_length=80)
    tax_filing_status: TaxFilingStatus
    immigration_status_summary: ImmigrationStatus
    is_anyone_pregnant: bool
    has_current_health_coverage: bool
    recorded_at: str = Field(default_factory=_now_iso)

    @field_validator("state_code")
    @classmethod
    def _upper(cls, value: str) -> str:
        upper = value.upper()
        if not upper.isalpha():
            raise ValueError("state_code must be two letters, for example 'CA'")
        return upper

    @field_validator("member_ages")
    @classmethod
    def _ages_in_range(cls, ages: list[int]) -> list[int]:
        for age in ages:
            if not 0 <= age <= MAX_REASONABLE_AGE:
                raise ValueError(f"age {age} is outside 0-{MAX_REASONABLE_AGE}")
        return ages

    @model_validator(mode="after")
    def _size_matches_ages(self) -> HouseholdProfile:
        if len(self.member_ages) != self.household_size:
            raise ValueError(
                f"household_size is {self.household_size} but {len(self.member_ages)} "
                "member ages were given; the tax household must be listed in full"
            )
        return self


class IncomeDetails(BaseModel):
    """Projected annual household MAGI and the figures behind it.

    Medi-Cal and Marketplace eligibility both run on *projected annual* modified
    adjusted gross income, not on last month's pay. Storing the monthly inputs
    alongside the annual projection keeps the arithmetic auditable when a
    caseworker or the user disputes the result.
    """

    model_config = ConfigDict(extra="forbid")

    monthly_earned_income_usd: float = Field(ge=0, le=1_000_000)
    monthly_unearned_income_usd: float = Field(ge=0, le=1_000_000)
    monthly_pre_tax_deductions_usd: float = Field(ge=0, le=1_000_000)
    projected_annual_income_usd: float = Field(ge=0, le=12_000_000)
    income_is_variable: bool
    basis: str = Field(
        description=(
            "How projected_annual_income_usd was derived: 'reported_annual' when "
            "the user gave an annual figure, 'monthly_x12' when it was "
            "extrapolated from the monthly inputs."
        )
    )
    recorded_at: str = Field(default_factory=_now_iso)
