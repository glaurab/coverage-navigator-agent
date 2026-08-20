"""Intake tools: capture the household and its income once, correctly.

Both tools write to session state so that later stages -- screening, checklist,
drafting -- read one agreed set of facts instead of re-deriving them from the
conversation, where a number can drift between turns.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from app.config import state_keys
from app.data.programs import (
    SUPPORTED_STATES,
    UNSUPPORTED_STATE_REFERRAL,
    ImmigrationStatus,
    TaxFilingStatus,
)
from app.schemas.common import succeed
from app.schemas.household import HouseholdProfile, IncomeDetails
from app.tools.guardrails import guided_tool

MONTHS_PER_YEAR = 12


@guided_tool
def record_household_profile(
    household_size: int,
    member_ages: list[int],
    state_code: str,
    county: str,
    tax_filing_status: str,
    immigration_status_summary: str,
    is_anyone_pregnant: bool,
    has_current_health_coverage: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Record who is in the household. Call this before any eligibility screening.

    The tax household -- everyone the applicant files taxes with, whether or not
    they want coverage -- is what Medi-Cal and Covered California count, so
    member_ages must list every one of them and its length must equal
    household_size.

    Args:
        household_size: Number of people in the tax household, from 1 to 20.
        member_ages: Age in years of every household member, one entry per person.
        state_code: Two-letter state code of the household's residence, e.g. "CA".
        county: County of residence. Several California programs are county-specific.
        tax_filing_status: One of "single", "married_filing_jointly",
            "married_filing_separately", "head_of_household",
            "qualifying_surviving_spouse", "does_not_file".
        immigration_status_summary: One of "us_citizen", "lawfully_present",
            "undocumented", "unsure". Ask for this category only; never ask for
            document or case numbers.
        is_anyone_pregnant: Whether anyone in the household is pregnant. Pregnancy
            raises the Medi-Cal income limit and adds household members.
        has_current_health_coverage: Whether anyone currently has health coverage.

    Returns:
        A result envelope whose data is the recorded household profile.
    """
    profile = HouseholdProfile(
        household_size=household_size,
        member_ages=member_ages,
        state_code=state_code,
        county=county,
        tax_filing_status=TaxFilingStatus(tax_filing_status),
        immigration_status_summary=ImmigrationStatus(immigration_status_summary),
        is_anyone_pregnant=is_anyone_pregnant,
        has_current_health_coverage=has_current_health_coverage,
    )

    notes: list[str] = []
    if profile.state_code not in SUPPORTED_STATES:
        notes.append(
            f"{profile.state_code} is recorded, but program screening is only available "
            f"for {', '.join(sorted(SUPPORTED_STATES))}. {UNSUPPORTED_STATE_REFERRAL}"
        )
    if profile.is_anyone_pregnant:
        notes.append(
            "For Medi-Cal, a pregnant person counts as herself plus the number of "
            "expected children, which can lower the household's FPL percentage. "
            "Confirm the expected number of children before screening."
        )
    if any(age >= 65 for age in profile.member_ages):
        notes.append(
            "Someone in this household is 65 or over. That person is screened under "
            "non-MAGI Medi-Cal, which has different rules and a resource test this "
            "tool does not apply."
        )

    tool_context.state[state_keys.HOUSEHOLD_PROFILE] = profile.model_dump(mode="json")
    tool_context.state[state_keys.USER_COUNTY] = profile.county
    return succeed(profile, notes=notes)


@guided_tool
def record_income_details(
    monthly_earned_income_usd: float,
    monthly_unearned_income_usd: float,
    monthly_pre_tax_deductions_usd: float,
    reported_annual_income_usd: float,
    income_is_variable: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Record household income and project it to an annual figure.

    Medi-Cal and Covered California both measure *projected annual* modified
    adjusted gross income for the coverage year, not last month's pay. If the
    household can state an annual figure, pass it as reported_annual_income_usd
    and it is used as-is; otherwise pass 0 and the monthly figures are
    extrapolated as (earned + unearned - deductions) x 12.

    Args:
        monthly_earned_income_usd: Gross monthly wages, salary and self-employment
            income for the whole household, before taxes.
        monthly_unearned_income_usd: Monthly unemployment, Social Security,
            retirement, alimony and other unearned income for the whole household.
        monthly_pre_tax_deductions_usd: Monthly deductions that reduce MAGI, such
            as deductible self-employment expenses, student loan interest and
            pre-tax retirement contributions. Pass 0 if there are none.
        reported_annual_income_usd: The household's own estimate of total annual
            income for the coverage year. Pass 0 when they cannot estimate it.
        income_is_variable: Whether income changes from month to month, for example
            seasonal, gig or hourly work with fluctuating shifts.

    Returns:
        A result envelope whose data is the recorded income details, including the
        projected annual income used for screening.
    """
    if reported_annual_income_usd > 0:
        projected = float(reported_annual_income_usd)
        basis = "reported_annual"
    else:
        net_monthly = (
            monthly_earned_income_usd
            + monthly_unearned_income_usd
            - monthly_pre_tax_deductions_usd
        )
        projected = round(max(net_monthly, 0.0) * MONTHS_PER_YEAR, 2)
        basis = "monthly_x12"

    details = IncomeDetails(
        monthly_earned_income_usd=monthly_earned_income_usd,
        monthly_unearned_income_usd=monthly_unearned_income_usd,
        monthly_pre_tax_deductions_usd=monthly_pre_tax_deductions_usd,
        projected_annual_income_usd=projected,
        income_is_variable=income_is_variable,
        basis=basis,
    )

    notes: list[str] = []
    if basis == "monthly_x12":
        notes.append(
            "Annual income was extrapolated from monthly figures. Confirm the yearly "
            "total with the household before relying on the screening result."
        )
    if income_is_variable:
        notes.append(
            "Income is variable. Medi-Cal looks at current monthly income while "
            "Covered California looks at the annual estimate, so a household with "
            "swings can qualify for Medi-Cal in some months and a subsidy in others."
        )
    if projected == 0:
        notes.append(
            "Projected annual income is zero. Households with no income are usually "
            "eligible for Medi-Cal; confirm no income source was overlooked."
        )

    tool_context.state[state_keys.INCOME_DETAILS] = details.model_dump(mode="json")
    return succeed(details, notes=notes)
