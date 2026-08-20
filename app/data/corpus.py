"""The retrieval corpus: which public documents are in it, and who published them.

This table is the reason retrieval can be cited at all. Agent Platform Search
tells the tool *which* document matched a query; everything a user is shown
about that document -- its title, its publisher, its URL -- is read from here,
not from the index. Three consequences, all deliberate:

* A passage from a document not listed here cannot be cited, so it is dropped.
  An unattributable snippet about a deadline is worse than no snippet.
* Re-ingesting the corpus cannot silently change a citation, because the
  citation never came from the ingested bytes.
* The corpus is reviewable in a diff. Adding a source is a code change with an
  author and a reason, which is the standard the eligibility thresholds in
  :mod:`app.data.programs` are already held to.

The split with :mod:`app.data.programs` is the one from the project plan and it
is load-bearing: **numbers that decide anything are code, prose that explains
them is corpus.** Nothing here is ever used to compute eligibility.

``scripts/build_corpus.py`` fetches exactly the URLs below and uploads each one
as ``documents/<document_id>`` with the source's own extension. The GCS object
name, minus that extension, is the join key back to this table.

Every source here is served to an automated client and is either the primary
text or a publisher's own fact sheet about it. Three obvious publishers are
absent rather than worked around, and the substitutions matter enough to name:

* ``dhcs.ca.gov`` sits behind Imperva and ``medicaid.gov`` and ``aspe.hhs.gov``
  return 403 to any non-browser client.
* ``coveredca.com`` renders its explainers in the browser, so a fetch returns a
  page shell. California's own material is therefore the statutes themselves
  (Welfare and Institutions Code, Health and Safety Code) rather than a
  paraphrase of them, and the federal side is covered by CMS's Marketplace
  technical-assistance PDFs, which are the source those explainers summarise.
* The primary source behind :mod:`app.data.fpl` is in the corpus as the Federal
  Register notice, not the HHS summary page.

Statutes are in the corpus for a specific reason and not as decoration: when
someone asks *why* the answer is what it is -- why 400% of the poverty line,
why immigration status does not bar Medi-Cal -- a paraphrase invites doubt and
the section number ends it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from app.data.programs import ProgramId

CORPUS_DOCUMENT_PREFIX: Final = "documents/"
"""Object-name prefix inside the corpus bucket. Also the parsing rule that
turns a search hit's GCS link back into a ``document_id``."""


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """One public document in the retrieval corpus."""

    document_id: str
    """Stable slug. Names the GCS object and joins a search hit to this row.
    Never reuse one for different content -- an old citation would survive."""

    title: str
    publisher: str
    source_url: str

    programs: tuple[ProgramId, ...]
    """Programs this document speaks to. Empty means it is general background
    rather than program-specific."""

    covers: str
    """What a navigator would reach for this document to answer. Read by
    humans reviewing the corpus, not by the model."""

    @property
    def citation(self) -> str:
        """The citation string shown to the user, verbatim."""
        return f"{self.title} -- {self.publisher}, {self.source_url}"

    @property
    def is_pdf(self) -> bool:
        """Whether the source is a PDF, which is ingested as-is.

        Agent Platform Search extracts PDF text itself and does it better than
        a scraper would, so the build script uploads those bytes untouched
        instead of flattening a two-column fact sheet into one column of prose.
        """
        return self.source_url.lower().endswith(".pdf")

    @property
    def object_name(self) -> str:
        """The file name this document takes inside ``documents/``."""
        return f"{self.document_id}{'.pdf' if self.is_pdf else '.txt'}"


CORPUS_DOCUMENTS: Final[tuple[CorpusDocument, ...]] = (
    # --- Federal: Marketplace, subsidies, and the Medicaid boundary ---------
    # HealthCare.gov's own /lower-costs/ hub was in this list and was removed:
    # it extracts to two kilobytes of link text and inlined glossary tooltips,
    # and cms-aptc-csr-basics covers the same ground as prose.
    CorpusDocument(
        document_id="healthcare-gov-special-enrollment",
        title="Special Enrollment Periods for the Health Insurance Marketplace",
        publisher="HealthCare.gov, Centers for Medicare & Medicaid Services",
        source_url=(
            "https://www.healthcare.gov/coverage-outside-open-enrollment/"
            "special-enrollment-period/"
        ),
        programs=(ProgramId.COVERED_CA_PTC, ProgramId.CA_STATE_PREMIUM_SUBSIDY),
        covers=(
            "Deadlines. Which life events open an enrolment window and how long "
            "it stays open -- the single most time-critical thing this agent is "
            "asked about."
        ),
    ),
    CorpusDocument(
        document_id="healthcare-gov-medicaid-chip",
        title="Getting Medicaid and CHIP coverage",
        publisher="HealthCare.gov, Centers for Medicare & Medicaid Services",
        source_url="https://www.healthcare.gov/medicaid-chip/getting-medicaid-chip/",
        programs=(ProgramId.MEDI_CAL_ADULT, ProgramId.MEDI_CAL_CHILD),
        covers=(
            "That Medicaid and CHIP enrol year round with no open-enrolment "
            "window, and how a Marketplace application reaches the state agency."
        ),
    ),
    CorpusDocument(
        document_id="healthcare-gov-immigration-status",
        title="Immigration status and the Health Insurance Marketplace",
        publisher="HealthCare.gov, Centers for Medicare & Medicaid Services",
        source_url="https://www.healthcare.gov/immigrants/immigration-status/",
        programs=(ProgramId.COVERED_CA_PTC,),
        covers=(
            "The list of statuses that count as lawfully present, and what "
            "information a mixed-status household has to give."
        ),
    ),
    CorpusDocument(
        document_id="irs-premium-tax-credit-basics",
        title="The Premium Tax Credit - The basics",
        publisher="Internal Revenue Service",
        source_url=(
            "https://www.irs.gov/affordable-care-act/individuals-and-families/"
            "the-premium-tax-credit-the-basics"
        ),
        programs=(ProgramId.COVERED_CA_PTC,),
        covers=(
            "Advance payments, reconciliation at tax time, and why an income "
            "estimate that turns out low creates a repayment. The part people "
            "are least often warned about."
        ),
    ),
    # --- Federal: CMS technical assistance for Marketplace assisters --------
    # These are the training material CMS writes for navigators and certified
    # application counsellors -- the same job this agent does, documented by the
    # agency that runs the Marketplace. They are PDFs, uploaded as PDFs.
    CorpusDocument(
        document_id="cms-aptc-csr-basics",
        title="The Basics of Advance Payments of the Premium Tax Credit and "
        "Cost-Sharing Reductions",
        publisher="Centers for Medicare & Medicaid Services, Marketplace",
        source_url=(
            "https://marketplace.cms.gov/technical-assistance-resources/"
            "aptc-csr-basics.pdf"
        ),
        programs=(ProgramId.COVERED_CA_PTC, ProgramId.CA_STATE_PREMIUM_SUBSIDY),
        covers=(
            "The mechanics behind the subsidy estimate this agent produces: how "
            "the benchmark plan sets the credit, which silver plans carry "
            "cost-sharing reductions, and what reconciliation does at tax time."
        ),
    ),
    CorpusDocument(
        document_id="cms-medicaid-chip-overview",
        title="Medicaid and CHIP: An Overview for Marketplace Assisters",
        publisher="Centers for Medicare & Medicaid Services, Marketplace",
        source_url=(
            "https://marketplace.cms.gov/technical-assistance-resources/"
            "medicaid-chip-overview.pdf"
        ),
        programs=(
            ProgramId.MEDI_CAL_ADULT,
            ProgramId.MEDI_CAL_CHILD,
            ProgramId.MEDI_CAL_NON_MAGI,
            ProgramId.MEDI_CAL_PREGNANCY,
        ),
        covers=(
            "MAGI and non-MAGI eligibility groups, household composition and "
            "countable income -- the federal rules underneath every Medi-Cal "
            "threshold in app/data/programs.py."
        ),
    ),
    CorpusDocument(
        document_id="cms-transitioning-from-medicaid",
        title="Transitioning from Medicaid or CHIP to Marketplace Coverage",
        publisher="Centers for Medicare & Medicaid Services, Marketplace",
        source_url=(
            "https://marketplace.cms.gov/technical-assistance-resources/"
            "transitioning-from-medicaid.pdf"
        ),
        programs=(ProgramId.MEDI_CAL_ADULT, ProgramId.COVERED_CA_PTC),
        covers=(
            "What happens when income rises past the Medi-Cal line: the loss-of-"
            "coverage special enrolment window, and the gap that opens if nobody "
            "acts inside it. The most common way people fall out of coverage."
        ),
    ),
    CorpusDocument(
        document_id="cms-employer-coverage-offer",
        title="Offers of Employer-Sponsored Coverage and Marketplace Eligibility",
        publisher="Centers for Medicare & Medicaid Services, Marketplace",
        source_url=(
            "https://marketplace.cms.gov/technical-assistance-resources/"
            "offer-of-employer-sponsored-coverage.pdf"
        ),
        programs=(ProgramId.COVERED_CA_PTC,),
        covers=(
            "The affordability and minimum-value tests that decide whether a job "
            "offer disqualifies someone from a premium tax credit, including the "
            "family-coverage rule. The screener asks about employer coverage for "
            "exactly this reason and needs somewhere to send the follow-up."
        ),
    ),
    CorpusDocument(
        document_id="cms-pregnancy-newborn-coverage",
        title="Coverage Options for Pregnancy, Prenatal Care and Newborns",
        publisher="Centers for Medicare & Medicaid Services, Marketplace",
        source_url=(
            "https://marketplace.cms.gov/technical-assistance-resources/"
            "pregnancy-prenatal-care-newborn-coverage-options.pdf"
        ),
        programs=(ProgramId.MEDI_CAL_PREGNANCY, ProgramId.MCAP),
        covers=(
            "How pregnancy changes eligibility and household size, and the "
            "automatic coverage a newborn gets. Backs the pregnancy branch of "
            "the screener, which is the one with a deadline attached."
        ),
    ),
    # --- Federal Register: the poverty guidelines themselves ----------------
    CorpusDocument(
        document_id="fr-2026-poverty-guidelines",
        title="Annual Update of the HHS Poverty Guidelines (2026)",
        publisher="U.S. Department of Health and Human Services, Federal Register",
        source_url="https://www.federalregister.gov/d/2026-00755",
        programs=(),
        covers=(
            "The primary source for the 2026 table in app/data/fpl.py, including "
            "the separate Alaska and Hawaii figures and the effective date."
        ),
    ),
    CorpusDocument(
        document_id="fr-2025-poverty-guidelines",
        title="Annual Update of the HHS Poverty Guidelines (2025)",
        publisher="U.S. Department of Health and Human Services, Federal Register",
        source_url="https://www.federalregister.gov/d/2025-01377",
        programs=(),
        covers=(
            "The prior-year table, which is the one a 2026 Marketplace "
            "determination actually uses under 26 CFR 1.36B-1(h)."
        ),
    ),
    # --- California ----------------------------------------------------------
    CorpusDocument(
        document_id="ca-wic-14007-8",
        title="California Welfare and Institutions Code section 14007.8",
        publisher="California Legislative Information",
        source_url=(
            "https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml"
            "?lawCode=WIC&sectionNum=14007.8"
        ),
        programs=(ProgramId.MEDI_CAL_ADULT,),
        covers=(
            "That full-scope Medi-Cal is available to income-eligible adults "
            "regardless of immigration status. The single most consequential "
            "document in the corpus for the people this agent exists for, and "
            "the one where a paraphrase is not good enough -- someone deciding "
            "whether it is safe to apply deserves the statute."
        ),
    ),
    CorpusDocument(
        document_id="ca-wic-14005-7",
        title="California Welfare and Institutions Code section 14005.7",
        publisher="California Legislative Information",
        source_url=(
            "https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml"
            "?lawCode=WIC&sectionNum=14005.7"
        ),
        programs=(ProgramId.MEDI_CAL_NON_MAGI,),
        covers=(
            "Share of cost: how someone over the Medi-Cal income limit can still "
            "get Medi-Cal by spending down to the maintenance need level. The "
            "answer to 'I was told I earn too much', which the screener alone "
            "cannot give."
        ),
    ),
    CorpusDocument(
        document_id="ca-hsc-fair-pricing-act",
        title="Hospital Fair Pricing Policies, Health and Safety Code sections "
        "127400-127446",
        publisher="California Legislative Information",
        source_url=(
            "https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml"
            "?lawCode=HSC&division=107.&title=&part=2.&chapter=2.5.&article=1."
        ),
        programs=(ProgramId.HOSPITAL_FINANCIAL_ASSISTANCE,),
        covers=(
            "The whole Act, not just the threshold: section 127405 carries the "
            "400% FPL charity-care limit that app/data/programs.py applies, and "
            "the surrounding sections carry what the hospital owes in return -- "
            "written notice, a screening before collections, a cap on what an "
            "uninsured patient can be charged. HCAI's own programme page was "
            "considered and rejected: it is a hub of links, and the statute is "
            "what someone arguing with a billing department can actually quote."
        ),
    ),
)

_BY_ID: Final[Mapping[str, CorpusDocument]] = MappingProxyType(
    {document.document_id: document for document in CORPUS_DOCUMENTS}
)


def document_for_gcs_uri(uri: str) -> CorpusDocument | None:
    """Resolve a search hit's GCS object back to its corpus entry.

    Args:
        uri: The ``gs://bucket/documents/<id>.<ext>`` link on a search result.

    Returns:
        The matching document, or ``None`` if the index returned something this
        table does not vouch for -- a leftover object from an earlier corpus,
        or a file uploaded outside the build script. Callers drop those rather
        than cite them.
    """
    if not uri:
        return None
    name = uri.rsplit("/", 1)[-1]
    # Slugs never contain a dot, so everything from the first one is extension.
    return _BY_ID.get(name.split(".", 1)[0])


def document_by_id(document_id: str) -> CorpusDocument | None:
    """Look a corpus document up by its slug.

    Args:
        document_id: The stable slug, as used in the GCS object name.

    Returns:
        The matching document, or ``None``.
    """
    return _BY_ID.get(document_id)


__all__ = [
    "CORPUS_DOCUMENTS",
    "CORPUS_DOCUMENT_PREFIX",
    "CorpusDocument",
    "document_by_id",
    "document_for_gcs_uri",
]
