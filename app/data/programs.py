"""California coverage-program rules, versioned by coverage year.

Each threshold carries the authority it comes from. The agent is instructed
never to state an eligibility conclusion without the matching ``citation``, so
these strings end up in front of the user rather than sitting in a comment.

Scope is deliberately narrow: California only. A screener that quietly applies
California's rules to a Texas household would be worse than one that refuses,
so :data:`SUPPORTED_STATES` gates every screening tool and the unsupported case
returns an explicit failure with a pointer to the right resource.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

SUPPORTED_STATES: frozenset[str] = frozenset({"CA"})

UNSUPPORTED_STATE_REFERRAL = (
    "Only California is supported today. For other states, healthcare.gov "
    "(1-800-318-2596) can screen for Marketplace and Medicaid coverage, and "
    "findahealthcenter.hrsa.gov lists sliding-scale clinics nationwide."
)


class ImmigrationStatus(StrEnum):
    """Coarse status buckets. Deliberately coarse: the agent must not collect
    document numbers or case details it does not need to screen."""

    US_CITIZEN = "us_citizen"
    LAWFULLY_PRESENT = "lawfully_present"
    UNDOCUMENTED = "undocumented"
    UNSURE = "unsure"


class TaxFilingStatus(StrEnum):
    SINGLE = "single"
    MARRIED_FILING_JOINTLY = "married_filing_jointly"
    MARRIED_FILING_SEPARATELY = "married_filing_separately"
    HEAD_OF_HOUSEHOLD = "head_of_household"
    QUALIFYING_SURVIVING_SPOUSE = "qualifying_surviving_spouse"
    DOES_NOT_FILE = "does_not_file"


class ProgramId(StrEnum):
    """Every program this agent can screen for or draft an application to."""

    MEDI_CAL_ADULT = "medi_cal_adult"
    MEDI_CAL_CHILD = "medi_cal_child"
    MEDI_CAL_NON_MAGI = "medi_cal_non_magi"
    MEDI_CAL_PREGNANCY = "medi_cal_pregnancy"
    MCAP = "mcap"
    COVERED_CA_PTC = "covered_ca_ptc"
    CA_STATE_PREMIUM_SUBSIDY = "ca_state_premium_subsidy"
    HOSPITAL_FINANCIAL_ASSISTANCE = "hospital_financial_assistance"


@dataclass(frozen=True, slots=True)
class MagiCategory:
    """One MAGI Medi-Cal eligibility category.

    ``label`` is the only field here that reaches a person, so it says what the
    program is rather than what it is called internally. The eval caught the
    agent quoting "MAGI Medi-Cal for adults (ACA expansion group)" straight out
    of this file: correct, verbatim, and two acronyms of noise to somebody who
    has never applied for anything. The technical name lives in ``citation``,
    where a caseworker checking the rule will look for it.
    """

    program_id: ProgramId
    label: str
    min_age: int
    max_age: int
    upper_fpl_percent: float
    citation: str
    lower_fpl_percent: float = 0.0


@dataclass(frozen=True, slots=True)
class CoverageYearRules:
    """Everything that can change from one coverage year to the next."""

    coverage_year: int

    # --- MAGI Medi-Cal -----------------------------------------------------
    magi_categories: tuple[MagiCategory, ...]
    magi_has_asset_test: bool
    medi_cal_immigration_note: str

    # --- Covered California / premium tax credit ---------------------------
    ptc_lower_fpl_percent: float
    ptc_upper_fpl_percent: float | None
    ptc_has_income_cliff: bool
    ptc_repayment_caps_apply: bool
    ptc_citation: str
    ptc_context_note: str
    state_subsidy_upper_fpl_percent: float
    state_subsidy_citation: str

    # --- Hospital financial assistance -------------------------------------
    charity_care_upper_fpl_percent: float
    charity_care_high_medical_cost_ratio: float
    charity_care_has_asset_test: bool
    charity_care_citation: str


_CA_MAGI_CATEGORIES_2026: tuple[MagiCategory, ...] = (
    MagiCategory(
        program_id=ProgramId.MEDI_CAL_CHILD,
        label="Medi-Cal for children, under the income-based rules (including the Optional Targeted Low-Income Children's Program)",
        min_age=0,
        max_age=18,
        upper_fpl_percent=266.0,
        citation="California DHCS MAGI Medi-Cal income limits, children ages 0-18 (Welf. & Inst. Code 14005.26)",
    ),
    MagiCategory(
        program_id=ProgramId.MEDI_CAL_ADULT,
        label="Medi-Cal for adults, under the income-based rules (the group added by the Affordable Care Act)",
        min_age=19,
        max_age=64,
        upper_fpl_percent=138.0,
        citation="42 U.S.C. 1396a(a)(10)(A)(i)(VIII); California DHCS MAGI Medi-Cal adult limit of 138% FPL",
    ),
)

_CA_PREGNANCY_CATEGORY_2026 = MagiCategory(
    program_id=ProgramId.MEDI_CAL_PREGNANCY,
    label="Pregnancy-related Medi-Cal",
    min_age=0,
    max_age=120,
    upper_fpl_percent=213.0,
    citation="California DHCS pregnancy-related Medi-Cal income limit of 213% FPL",
)

_CA_MCAP_CATEGORY_2026 = MagiCategory(
    program_id=ProgramId.MCAP,
    label="Medi-Cal Access Program for pregnancy, for income above the Medi-Cal limit",
    min_age=0,
    max_age=120,
    lower_fpl_percent=213.0,
    upper_fpl_percent=322.0,
    citation="California DHCS Medi-Cal Access Program, 213%-322% FPL",
)

_RULES: Mapping[int, CoverageYearRules] = MappingProxyType(
    {
        2026: CoverageYearRules(
            coverage_year=2026,
            magi_categories=_CA_MAGI_CATEGORIES_2026,
            magi_has_asset_test=False,
            medi_cal_immigration_note=(
                "California offers full-scope Medi-Cal to income-eligible residents of every "
                "age regardless of immigration status; satisfactory immigration status is not "
                "required and applying does not make someone a public charge."
            ),
            ptc_lower_fpl_percent=100.0,
            ptc_upper_fpl_percent=400.0,
            ptc_has_income_cliff=True,
            ptc_repayment_caps_apply=False,
            ptc_citation=(
                "26 U.S.C. 36B. The American Rescue Plan enhanced credits expired 2025-12-31 "
                "and were not extended, so for 2026 coverage the credit is limited to "
                "households between 100% and 400% FPL."
            ),
            ptc_context_note=(
                "Because the enhanced credits lapsed, income even slightly above 400% FPL "
                "means no premium tax credit at all, and excess advance credits must be repaid "
                "in full at tax time. Income over 400% FPL is a basis for a hardship "
                "exemption, which Covered California can grant and which allows a "
                "Catastrophic plan."
            ),
            state_subsidy_upper_fpl_percent=165.0,
            state_subsidy_citation=(
                "Covered California state premium assistance for the 2026 plan year, available "
                "to enrollees up to 165% FPL"
            ),
            charity_care_upper_fpl_percent=400.0,
            charity_care_high_medical_cost_ratio=0.10,
            charity_care_has_asset_test=False,
            charity_care_citation=(
                "California Hospital Fair Pricing Act, Health & Safety Code 127405, as amended "
                "by AB 1020 (Stats. 2021, ch. 473): hospitals must make uninsured patients and "
                "patients with high medical costs at or below 400% FPL eligible for charity "
                "care or discounted payment, with no asset test."
            ),
        )
    }
)

DEFAULT_COVERAGE_YEAR = 2026
SUPPORTED_COVERAGE_YEARS: tuple[int, ...] = tuple(sorted(_RULES))


class UnsupportedCoverageYearError(LookupError):
    """Raised when asked for a coverage year this build has no rules for."""


def rules_for(coverage_year: int) -> CoverageYearRules:
    """Return the California program rules for a coverage year.

    Raises:
        UnsupportedCoverageYearError: If the year has not been researched and
            encoded. Guessing forward is not acceptable here -- thresholds move
            for policy reasons, not by formula.
    """
    try:
        return _RULES[coverage_year]
    except KeyError as exc:
        raise UnsupportedCoverageYearError(
            f"No California program rules on file for coverage year {coverage_year}. "
            f"Years available: {list(SUPPORTED_COVERAGE_YEARS)}."
        ) from exc


def pregnancy_categories(coverage_year: int) -> tuple[MagiCategory, MagiCategory]:
    """Return the (Medi-Cal pregnancy, MCAP) categories for a coverage year."""
    rules_for(coverage_year)  # validate the year
    return _CA_PREGNANCY_CATEGORY_2026, _CA_MCAP_CATEGORY_2026


def age_category(coverage_year: int, age: int) -> MagiCategory | None:
    """Return the MAGI category covering ``age``, or ``None`` if there is none.

    Ages 65 and over fall outside MAGI Medi-Cal: they are screened under the
    non-MAGI rules, which apply a resource test this agent does not implement.
    Returning ``None`` is what routes those households to a human navigator.
    """
    for category in rules_for(coverage_year).magi_categories:
        if category.min_age <= age <= category.max_age:
            return category
    return None
