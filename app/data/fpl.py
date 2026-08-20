"""Versioned HHS poverty guideline tables and the rules for picking the right one.

Every benefit determination this agent makes is a percentage of the federal
poverty level (FPL), so the numbers below are the single most load-bearing data
in the codebase. Three properties make them trustworthy:

1. **Versioned, not "current".** HHS republishes the guidelines every January.
   Each table records ``effective_from`` and the Federal Register citation it
   came from, so a determination can always be traced back to the table that
   produced it.
2. **Program-aware selection.** The table in force today is *not* the table
   every program uses. Medicaid/CHIP switches to the new guidelines as soon as
   they take effect, while the Marketplace premium tax credit for a coverage
   year uses the guidelines in effect on the first day of that year's open
   enrollment -- i.e. the *prior* year's table (26 CFR 1.36B-1(h)). Getting this
   backwards silently misprices every subsidy estimate.
3. **A staleness tripwire.** If this module is still running in February of a
   year newer than the newest table it knows about, HHS has published
   guidelines we do not have and every downstream answer is suspect. Rather
   than quietly returning last year's numbers, :func:`select_table` raises
   :class:`StaleReferenceDataError` and the tool layer turns that into a
   user-visible failure telling the person to check the current guidelines.

Sources
-------
2026 guidelines: 91 FR (FR Doc. 2026-00755), published 2026-01-15, effective
2026-01-13.
2025 guidelines: 90 FR (FR Doc. 2025-01377), published 2025-01-17, effective
2025-01-15.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from types import MappingProxyType

MAX_HOUSEHOLD_SIZE = 20
"""Upper bound accepted for a household. Guidelines are published through size
8 and extrapolated linearly above that, which is how HHS instructs readers to
handle larger families; past ~20 the input is almost certainly a typo."""


class FplRegion(StrEnum):
    """The three geographies HHS publishes separate guidelines for."""

    CONTIGUOUS = "contiguous_48_and_dc"
    ALASKA = "alaska"
    HAWAII = "hawaii"


class FplBasis(StrEnum):
    """Which guideline year a program measures income against."""

    MEDICAID = "medicaid"
    """Medicaid / CHIP / Medi-Cal: the guidelines currently in effect."""

    MARKETPLACE = "marketplace"
    """Marketplace premium tax credit and cost-sharing reductions: the
    guidelines in effect at the start of the coverage year's open enrollment,
    which is the prior calendar year's table (26 CFR 1.36B-1(h))."""

    CHARITY_CARE = "charity_care"
    """California Hospital Fair Pricing Act screening: the guidelines currently
    in effect (Health & Safety Code 127400 et seq. references "the federal
    poverty level" without fixing a year)."""


class StaleReferenceDataError(RuntimeError):
    """Raised when the newest table on file is too old to be trusted."""


@dataclass(frozen=True, slots=True)
class FplTable:
    """One year's poverty guidelines.

    The guideline for a household of size ``n`` is ``base + increment * (n - 1)``
    for the household's region, which is exactly how HHS publishes them.
    """

    guideline_year: int
    effective_from: date
    citation: str
    source_url: str
    _base: Mapping[FplRegion, int]
    _increment: Mapping[FplRegion, int]

    def poverty_line(self, region: FplRegion, household_size: int) -> int:
        """Return the 100% FPL annual income for this household, in whole USD."""
        if not 1 <= household_size <= MAX_HOUSEHOLD_SIZE:
            raise ValueError(
                f"household_size must be between 1 and {MAX_HOUSEHOLD_SIZE}, got {household_size}"
            )
        return self._base[region] + self._increment[region] * (household_size - 1)

    def percentage_of_poverty_line(
        self, region: FplRegion, household_size: int, annual_income_usd: float
    ) -> float:
        """Return annual income as a percentage of the 100% FPL, to 1 decimal."""
        if annual_income_usd < 0:
            raise ValueError("annual_income_usd must not be negative")
        line = self.poverty_line(region, household_size)
        return round(annual_income_usd / line * 100.0, 1)


def _table(
    guideline_year: int,
    effective_from: date,
    citation: str,
    source_url: str,
    contiguous: tuple[int, int],
    alaska: tuple[int, int],
    hawaii: tuple[int, int],
) -> FplTable:
    """Build a table from (base, per-additional-person) pairs."""
    return FplTable(
        guideline_year=guideline_year,
        effective_from=effective_from,
        citation=citation,
        source_url=source_url,
        _base=MappingProxyType(
            {
                FplRegion.CONTIGUOUS: contiguous[0],
                FplRegion.ALASKA: alaska[0],
                FplRegion.HAWAII: hawaii[0],
            }
        ),
        _increment=MappingProxyType(
            {
                FplRegion.CONTIGUOUS: contiguous[1],
                FplRegion.ALASKA: alaska[1],
                FplRegion.HAWAII: hawaii[1],
            }
        ),
    )


FPL_TABLES: tuple[FplTable, ...] = (
    _table(
        guideline_year=2026,
        effective_from=date(2026, 1, 13),
        citation="HHS 2026 Poverty Guidelines, FR Doc. 2026-00755 (published 2026-01-15)",
        source_url="https://aspe.hhs.gov/topics/poverty-economic-mobility/poverty-guidelines",
        contiguous=(15_960, 5_680),
        alaska=(19_950, 7_100),
        hawaii=(18_360, 6_530),
    ),
    _table(
        guideline_year=2025,
        effective_from=date(2025, 1, 15),
        citation="HHS 2025 Poverty Guidelines, FR Doc. 2025-01377 (published 2025-01-17)",
        source_url="https://aspe.hhs.gov/topics/poverty-economic-mobility/poverty-guidelines",
        contiguous=(15_650, 5_500),
        alaska=(19_550, 6_880),
        hawaii=(17_990, 6_330),
    ),
)
"""All known guideline tables, newest first."""

_TABLES_BY_YEAR: Mapping[int, FplTable] = MappingProxyType(
    {t.guideline_year: t for t in FPL_TABLES}
)

NEWEST_TABLE: FplTable = FPL_TABLES[0]

STALE_AFTER: date = date(NEWEST_TABLE.guideline_year + 1, 2, 1)
"""HHS publishes in mid-January. If we are past 1 February of the year after
our newest table and no newer table has been added, the data is stale."""


_STATE_REGIONS: Mapping[str, FplRegion] = MappingProxyType(
    {"AK": FplRegion.ALASKA, "HI": FplRegion.HAWAII}
)


def today() -> date:
    """Return the current UTC date. Isolated here so tests can monkeypatch it."""
    return datetime.now(UTC).date()


def region_for_state(state_code: str) -> FplRegion:
    """Map a two-letter USPS state code to its poverty-guideline region."""
    return _STATE_REGIONS.get(state_code.upper(), FplRegion.CONTIGUOUS)


def select_table(basis: FplBasis, coverage_year: int, as_of: date) -> FplTable:
    """Pick the guideline table a program must measure income against.

    Args:
        basis: Which program family is asking.
        coverage_year: The calendar year the benefit would cover. Only consulted
            for :attr:`FplBasis.MARKETPLACE`.
        as_of: The date the determination is being made.

    Raises:
        StaleReferenceDataError: If no table on file can serve the request.
    """
    if as_of >= STALE_AFTER:
        raise StaleReferenceDataError(
            f"The newest poverty guidelines on file are for {NEWEST_TABLE.guideline_year}, "
            f"but today is {as_of.isoformat()}. HHS publishes new guidelines each January, "
            "so these tables are out of date."
        )

    if basis is FplBasis.MARKETPLACE:
        # 26 CFR 1.36B-1(h): the applicable guidelines are the ones in effect on
        # the first day of the open enrollment period for the coverage year,
        # which is the prior year's table.
        wanted = coverage_year - 1
        table = _TABLES_BY_YEAR.get(wanted)
        if table is None:
            raise StaleReferenceDataError(
                f"Premium tax credits for {coverage_year} coverage use the {wanted} poverty "
                f"guidelines, which are not in this build. Years on file: "
                f"{sorted(_TABLES_BY_YEAR, reverse=True)}."
            )
        return table

    # Medicaid and charity care use whatever is currently in force.
    for table in FPL_TABLES:
        if as_of >= table.effective_from:
            return table

    raise StaleReferenceDataError(
        f"No poverty guidelines were in effect on {as_of.isoformat()}; the oldest table on "
        f"file takes effect {FPL_TABLES[-1].effective_from.isoformat()}."
    )
