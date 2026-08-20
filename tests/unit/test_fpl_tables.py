"""The poverty guideline tables are checked against the published figures.

Every number below was taken from the Federal Register notices cited in
``app.data.fpl``. If HHS publishes a new table and someone adds it, these tests
are what stops a transcription slip from silently moving thresholds.
"""

from __future__ import annotations

from datetime import date

import pytest

from app.data.fpl import (
    FPL_TABLES,
    FplBasis,
    FplRegion,
    StaleReferenceDataError,
    region_for_state,
    select_table,
)

# Published guidelines for the 48 contiguous states and DC, household sizes 1-8.
PUBLISHED_CONTIGUOUS = {
    2026: [15_960, 21_640, 27_320, 33_000, 38_680, 44_360, 50_040, 55_720],
    2025: [15_650, 21_150, 26_650, 32_150, 37_650, 43_150, 48_650, 54_150],
}
PUBLISHED_ALASKA_SIZE_1 = {2026: 19_950, 2025: 19_550}
PUBLISHED_HAWAII_SIZE_1 = {2026: 18_360, 2025: 17_990}

BEFORE_STALE = date(2026, 8, 19)


@pytest.mark.parametrize("guideline_year", sorted(PUBLISHED_CONTIGUOUS))
def test_contiguous_table_matches_published_figures(guideline_year: int) -> None:
    table = next(t for t in FPL_TABLES if t.guideline_year == guideline_year)
    actual = [
        table.poverty_line(FplRegion.CONTIGUOUS, size)
        for size in range(1, len(PUBLISHED_CONTIGUOUS[guideline_year]) + 1)
    ]
    assert actual == PUBLISHED_CONTIGUOUS[guideline_year]


@pytest.mark.parametrize("guideline_year", sorted(PUBLISHED_CONTIGUOUS))
def test_alaska_and_hawaii_have_their_own_guidelines(guideline_year: int) -> None:
    table = next(t for t in FPL_TABLES if t.guideline_year == guideline_year)
    assert (
        table.poverty_line(FplRegion.ALASKA, 1)
        == PUBLISHED_ALASKA_SIZE_1[guideline_year]
    )
    assert (
        table.poverty_line(FplRegion.HAWAII, 1)
        == PUBLISHED_HAWAII_SIZE_1[guideline_year]
    )


def test_households_larger_than_eight_extrapolate_by_the_increment() -> None:
    table = FPL_TABLES[0]
    size_eight = table.poverty_line(FplRegion.CONTIGUOUS, 8)
    size_nine = table.poverty_line(FplRegion.CONTIGUOUS, 9)
    assert size_nine - size_eight == 5_680


@pytest.mark.parametrize("size", [0, -1, 21])
def test_absurd_household_sizes_are_rejected(size: int) -> None:
    with pytest.raises(ValueError, match="household_size"):
        FPL_TABLES[0].poverty_line(FplRegion.CONTIGUOUS, size)


def test_percentage_is_rounded_to_one_decimal() -> None:
    table = next(t for t in FPL_TABLES if t.guideline_year == 2026)
    # Household of 3 at 100% is 27,320.
    assert table.percentage_of_poverty_line(FplRegion.CONTIGUOUS, 3, 27_320) == 100.0
    assert table.percentage_of_poverty_line(FplRegion.CONTIGUOUS, 3, 30_000) == 109.8


def test_negative_income_is_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        FPL_TABLES[0].percentage_of_poverty_line(FplRegion.CONTIGUOUS, 1, -1)


@pytest.mark.parametrize(
    ("state_code", "expected"),
    [
        ("CA", FplRegion.CONTIGUOUS),
        ("ca", FplRegion.CONTIGUOUS),
        ("AK", FplRegion.ALASKA),
        ("HI", FplRegion.HAWAII),
        ("DC", FplRegion.CONTIGUOUS),
    ],
)
def test_region_for_state(state_code: str, expected: FplRegion) -> None:
    assert region_for_state(state_code) is expected


def test_medicaid_uses_the_guidelines_in_force_today() -> None:
    table = select_table(FplBasis.MEDICAID, coverage_year=2026, as_of=BEFORE_STALE)
    assert table.guideline_year == 2026


def test_marketplace_uses_the_prior_year_guidelines() -> None:
    """26 CFR 1.36B-1(h): 2026 coverage is measured against the 2025 table."""
    table = select_table(FplBasis.MARKETPLACE, coverage_year=2026, as_of=BEFORE_STALE)
    assert table.guideline_year == 2025


def test_same_income_gives_a_different_percentage_per_basis() -> None:
    """The whole reason the basis parameter exists."""
    medicaid = select_table(FplBasis.MEDICAID, 2026, BEFORE_STALE)
    marketplace = select_table(FplBasis.MARKETPLACE, 2026, BEFORE_STALE)
    income, size = 30_000, 3
    assert medicaid.percentage_of_poverty_line(
        FplRegion.CONTIGUOUS, size, income
    ) != marketplace.percentage_of_poverty_line(FplRegion.CONTIGUOUS, size, income)


def test_medicaid_before_the_new_table_takes_effect_uses_the_old_one() -> None:
    table = select_table(FplBasis.MEDICAID, 2026, as_of=date(2026, 1, 5))
    assert table.guideline_year == 2025


def test_stale_tables_refuse_to_answer() -> None:
    with pytest.raises(StaleReferenceDataError, match="out of date"):
        select_table(FplBasis.MEDICAID, 2027, as_of=date(2027, 2, 1))


def test_marketplace_year_we_have_no_table_for_refuses_to_answer() -> None:
    with pytest.raises(StaleReferenceDataError, match="not in this build"):
        select_table(FplBasis.MARKETPLACE, coverage_year=2025, as_of=BEFORE_STALE)


def test_tables_are_ordered_newest_first() -> None:
    years = [t.guideline_year for t in FPL_TABLES]
    assert years == sorted(years, reverse=True)


def test_every_table_carries_a_citation() -> None:
    for table in FPL_TABLES:
        assert "FR Doc." in table.citation
        assert table.source_url.startswith("https://")
