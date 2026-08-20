"""The retrieval tool: search the corpus, return passages that can be cited.

This is a function tool rather than ADK's built-in ``VertexAiSearchTool``, and
the choice is the interesting part of this module.

``VertexAiSearchTool`` attaches the data store to the model request and lets the
model retrieve for itself. It is less code and it works. What it gives up is the
seam: the passages never pass through this process, so nothing here can decide
what is quotable. Grounding arrives as ``grounding_metadata`` beside the answer
rather than as a tool result, which means the citation rule in the constitution
-- pass citations through verbatim -- has nothing to bind to, the envelope
contract in :mod:`app.schemas.common` does not apply, and
``tests/unit/test_tool_declarations.py`` has no declaration to check.

Doing the search here buys three things that matter more than the saved code:

* **Every citation is vouched for.** A hit is resolved through
  :func:`app.data.corpus.document_for_gcs_uri`, and a document the table does
  not list is dropped rather than cited. An index can outlive a corpus change;
  the table cannot, because it is what the corpus *is*.
* **Titles and URLs come from version control**, not from whatever the crawler
  inferred, so a citation is reviewable in a diff before a user ever sees it.
* **Failure is a value.** An unreachable index returns ``CORPUS_UNAVAILABLE``
  with instructions, instead of a model quietly answering ungrounded because
  its retrieval turned up empty.

The search runs in ``CHUNKS`` mode: layout-aware chunks with their heading trail
attached, which is configured on the data store in
``deployment/terraform/single-project/search.tf``.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

from google.adk.tools import ToolContext
from google.api_core import exceptions as api_exceptions
from google.api_core.client_options import ClientOptions
from google.cloud import discoveryengine_v1 as discoveryengine

from app.config import search as search_config
from app.data.corpus import (
    CORPUS_DOCUMENTS,
    document_by_id,
    document_for_gcs_uri,
)
from app.observability.spans import span
from app.schemas.common import ErrorCode, fail, succeed
from app.schemas.research import CorpusPassage, CorpusSearchResult
from app.tools.guardrails import guided_tool

logger = logging.getLogger(__name__)

_UNAVAILABLE_REMEDIATION = (
    "Do not answer this question from memory. Tell the user you cannot reach "
    "your source documents right now, give them the official contact route for "
    "the program they asked about, and offer "
    "`escalate_to_human_navigator` if the question is time-sensitive."
)


@functools.lru_cache(maxsize=1)
def _client(endpoint: str | None) -> discoveryengine.SearchServiceClient:
    """Build the search client once per endpoint.

    Cached because constructing it resolves credentials, which is slow enough
    to notice on every turn and pointless to repeat.

    Args:
        endpoint: The regional API endpoint, or None for the global default.

    Returns:
        A Discovery Engine search client.
    """
    options = ClientOptions(api_endpoint=endpoint) if endpoint else None
    return discoveryengine.SearchServiceClient(client_options=options)


def _passages(response: Any) -> list[CorpusPassage]:
    """Turn a chunk-mode search response into citable passages.

    Args:
        response: The ``search`` pager.

    Returns:
        Passages for the chunks whose document is listed in
        :data:`app.data.corpus.CORPUS_DOCUMENTS`, best match first. Chunks from
        anything else are dropped, because there is nothing to attribute them
        to and an unattributable passage about a deadline is worse than none.
    """
    passages: list[CorpusPassage] = []
    for result in response.results:
        chunk = result.chunk
        document = document_for_gcs_uri(chunk.document_metadata.uri)
        if document is None:
            logger.warning(
                "Dropping a search hit for %r: not in app/data/corpus.py. The "
                "index is out of step with the corpus table.",
                chunk.document_metadata.uri,
            )
            continue
        text = chunk.content.strip()
        if not text:
            continue
        passages.append(
            CorpusPassage(
                rank=len(passages) + 1,
                document_id=document.document_id,
                title=document.title,
                publisher=document.publisher,
                source_url=document.source_url,
                passage=text[: search_config.MAX_PASSAGE_CHARS],
            )
        )
        if len(passages) == search_config.MAX_PASSAGES:
            break
    return passages


@guided_tool
def search_benefit_program_corpus(
    question: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Search the benefit-program document corpus for passages answering a question.

    The corpus is a fixed, reviewed set of public documents: HealthCare.gov and
    IRS guidance on Marketplace coverage and premium tax credits, CMS technical
    assistance for Marketplace assisters, the Federal Register poverty
    guidelines, and the California statutes behind Medi-Cal and hospital
    charity care. It does not contain anything about the current user, and it
    is not a web search.

    Call this before answering any question about how a program works. An empty
    result means the answer is not in these documents -- say so and offer the
    program's official contact route. It does not mean the rule does not exist.

    Args:
        question: The user's question, in their own words where possible. Full
            questions retrieve better than keywords, because the index matches
            on meaning: prefer "how long do I have to enrol after losing my
            job's insurance" over "special enrollment period length".

    Returns:
        A result envelope. On success, ``data`` holds the question, the matched
        passages with the title, publisher and URL of the document each came
        from, and how many documents the corpus holds; ``citations`` holds one
        formatted citation per document quoted, to be passed to the user
        verbatim.
    """
    serving_config = search_config.serving_config()
    if not serving_config:
        logger.error(
            "%s is not set; the researcher has no corpus to search.",
            search_config.SEARCH_SERVING_CONFIG_ENV,
        )
        return fail(
            ErrorCode.CORPUS_UNAVAILABLE,
            "My source documents are not available in this environment.",
            _UNAVAILABLE_REMEDIATION,
        )

    request = discoveryengine.SearchRequest(
        serving_config=serving_config,
        query=question,
        # Over-fetch: hits are dropped when the corpus table does not vouch for
        # them, so asking for exactly MAX_PASSAGES would silently return fewer.
        page_size=search_config.MAX_PASSAGES * 2,
        content_search_spec=discoveryengine.SearchRequest.ContentSearchSpec(
            search_result_mode=(
                discoveryengine.SearchRequest.ContentSearchSpec.SearchResultMode.CHUNKS
            ),
        ),
        query_expansion_spec=discoveryengine.SearchRequest.QueryExpansionSpec(
            condition=discoveryengine.SearchRequest.QueryExpansionSpec.Condition.AUTO,
        ),
        # People type "medical" for Medi-Cal and "obamacare" for the
        # Marketplace. Correcting the query beats returning nothing.
        spell_correction_spec=discoveryengine.SearchRequest.SpellCorrectionSpec(
            mode=discoveryengine.SearchRequest.SpellCorrectionSpec.Mode.AUTO,
        ),
    )

    # The span covers the round trip and the walk over the results, and stops
    # there: ADK's execute_tool span already covers the whole call, and the
    # useful question is how much of it was retrieval. Reading the results is
    # inside it deliberately -- the client returns a pager, so a transport
    # error can surface while iterating rather than from ``search()``, which is
    # also why ``_passages`` sits inside the ``try``.
    #
    # The question is not a span attribute. It is what the person typed.
    try:
        with span(
            "search.retrieve",
            page_size=request.page_size,
            question_length=len(question),
        ) as retrieval:
            response = _client(search_config.api_endpoint(serving_config)).search(
                request, timeout=search_config.SEARCH_TIMEOUT_SECONDS
            )
            passages = _passages(response)
            retrieval.set_attribute("passage_count", len(passages))
    except api_exceptions.GoogleAPICallError:
        logger.exception("Corpus search failed for %r", question)
        return fail(
            ErrorCode.CORPUS_UNAVAILABLE,
            "I could not reach my source documents just now.",
            _UNAVAILABLE_REMEDIATION,
        )

    result = CorpusSearchResult(
        question=question,
        passages=passages,
        documents_indexed=len(CORPUS_DOCUMENTS),
    )
    # One citation per document, in the order the passages came back, so the
    # agent can append them without deduplicating anything itself. The string
    # is CorpusDocument.citation and is not rebuilt here: a citation formatted
    # in two places is a citation that disagrees with itself eventually.
    citations = list(
        dict.fromkeys(
            document.citation
            for passage in passages
            if (document := document_by_id(passage.document_id)) is not None
        )
    )

    notes = []
    if not passages:
        notes.append(
            "Nothing in the corpus matched. Tell the user this is not covered "
            "by your sources and give them the program's official contact "
            "route. Do not answer from memory."
        )
    return succeed(result, notes=notes, citations=citations)
