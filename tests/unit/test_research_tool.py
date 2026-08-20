"""The corpus table and the retrieval tool that reads it.

The tool is tested against a fake search response rather than a live index. The
part worth testing is not whether Discovery Engine returns results -- it does --
but what this code does with them: which hits it refuses to cite, where the
citation string comes from, and what happens when the index is unreachable.
Every one of those is a decision made in ``app/tools/research.py``, and every
one of them fails silently in production if it is wrong.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.tools import ToolContext
from google.api_core import exceptions as api_exceptions
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from app.config import search as search_config
from app.data.corpus import (
    CORPUS_DOCUMENT_PREFIX,
    CORPUS_DOCUMENTS,
    document_by_id,
    document_for_gcs_uri,
)
from app.observability import spans
from app.schemas.common import ErrorCode
from app.schemas.research import CorpusSearchResult
from app.tools import research

SERVING_CONFIG = (
    "projects/test-project/locations/us/collections/default_collection"
    "/engines/test-search/servingConfigs/default_search"
)

BUCKET = "gs://test-project-corpus"


def _hit(object_name: str, content: str) -> SimpleNamespace:
    """One chunk-mode search result, shaped like the proto the client returns."""
    return SimpleNamespace(
        chunk=SimpleNamespace(
            content=content,
            document_metadata=SimpleNamespace(
                uri=f"{BUCKET}/{CORPUS_DOCUMENT_PREFIX}{object_name}"
            ),
        )
    )


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(search_config.SEARCH_SERVING_CONFIG_ENV, SERVING_CONFIG)


def _stub_search(
    monkeypatch: pytest.MonkeyPatch, results: list[Any] | Exception
) -> dict[str, Any]:
    """Replace the Discovery Engine client with one returning ``results``.

    Args:
        monkeypatch: The pytest fixture.
        results: Search results to return, or an exception to raise.

    Returns:
        A dict that captures the request the tool built, for assertions.
    """
    captured: dict[str, Any] = {}

    def search(request: Any, timeout: float) -> Any:
        captured["request"] = request
        captured["timeout"] = timeout
        if isinstance(results, Exception):
            raise results
        return SimpleNamespace(results=results)

    monkeypatch.setattr(
        research, "_client", lambda endpoint: SimpleNamespace(search=search)
    )
    return captured


# --- The corpus table -------------------------------------------------------


def test_every_document_id_is_unique() -> None:
    """Reusing a slug for different content silently rewrites an old citation."""
    ids = [document.document_id for document in CORPUS_DOCUMENTS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "document", CORPUS_DOCUMENTS, ids=[d.document_id for d in CORPUS_DOCUMENTS]
)
def test_every_document_is_citable(document: Any) -> None:
    """A corpus entry exists to be shown to a user, so it needs all three parts."""
    assert document.title.strip()
    assert document.publisher.strip()
    assert document.source_url.startswith("https://")
    assert document.covers.strip()
    assert document.citation.count(document.source_url) == 1


@pytest.mark.parametrize(
    "document", CORPUS_DOCUMENTS, ids=[d.document_id for d in CORPUS_DOCUMENTS]
)
def test_a_slug_never_contains_a_dot(document: Any) -> None:
    """document_for_gcs_uri splits on the first dot to strip the extension."""
    assert "." not in document.document_id
    assert re.fullmatch(r"[a-z0-9-]+", document.document_id)


@pytest.mark.parametrize(
    "document", CORPUS_DOCUMENTS, ids=[d.document_id for d in CORPUS_DOCUMENTS]
)
def test_an_uploaded_object_resolves_back_to_its_document(document: Any) -> None:
    """The round trip the tool depends on: object name in, citation out."""
    uri = f"{BUCKET}/{CORPUS_DOCUMENT_PREFIX}{document.object_name}"
    assert document_for_gcs_uri(uri) is document


def test_an_unknown_object_resolves_to_nothing() -> None:
    """A leftover object in the bucket must not become a citation."""
    assert document_for_gcs_uri(f"{BUCKET}/documents/some-old-draft.txt") is None
    assert document_for_gcs_uri("") is None


# --- The tool ---------------------------------------------------------------


def test_an_unconfigured_corpus_fails_loudly_rather_than_answering_emptily(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No data store must not look like a data store with nothing in it.

    Both would leave the researcher with no passages, but the honest sentences
    differ -- "not in my sources" versus "I cannot reach my sources" -- and only
    the error code tells the two apart.
    """
    monkeypatch.delenv(search_config.SEARCH_SERVING_CONFIG_ENV, raising=False)
    result = research.search_benefit_program_corpus(
        question="How long is a special enrollment period?",
        tool_context=tool_context,
    )
    assert result["status"] == "error"
    assert result["error_code"] == ErrorCode.CORPUS_UNAVAILABLE


def test_an_unreachable_index_is_a_failure_value_not_an_exception(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    _stub_search(monkeypatch, api_exceptions.ServiceUnavailable("backend down"))
    result = research.search_benefit_program_corpus(
        question="What is share of cost?", tool_context=tool_context
    )
    assert result["status"] == "error"
    assert result["error_code"] == ErrorCode.CORPUS_UNAVAILABLE
    assert "escalate_to_human_navigator" in result["remediation"]


def test_passages_are_returned_with_citations_from_the_corpus_table(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    """The citation must come from app/data/corpus.py, not from the index."""
    document = CORPUS_DOCUMENTS[0]
    _stub_search(monkeypatch, [_hit(document.object_name, "Some published text.")])

    result = research.search_benefit_program_corpus(
        question="When can I enrol?", tool_context=tool_context
    )

    assert result["status"] == "success"
    payload = CorpusSearchResult.model_validate(result["data"])
    assert payload.question == "When can I enrol?"
    assert payload.documents_indexed == len(CORPUS_DOCUMENTS)
    assert [p.passage for p in payload.passages] == ["Some published text."]
    assert payload.passages[0].title == document.title
    assert result["citations"] == [document.citation]


def test_a_hit_the_corpus_table_does_not_vouch_for_is_dropped(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    """An index can outlive a corpus change. An unattributable passage is worse
    than a missing one, so the stale hit goes and the good one stays."""
    good = CORPUS_DOCUMENTS[0]
    _stub_search(
        monkeypatch,
        [
            _hit("a-document-removed-last-month.txt", "Text nobody vouches for."),
            _hit(good.object_name, "Text somebody vouches for."),
        ],
    )

    result = research.search_benefit_program_corpus(
        question="Anything", tool_context=tool_context
    )

    payload = CorpusSearchResult.model_validate(result["data"])
    assert [p.document_id for p in payload.passages] == [good.document_id]
    assert payload.passages[0].rank == 1, "Ranks must be contiguous after a drop."
    assert result["citations"] == [good.citation]


def test_repeated_hits_on_one_document_produce_one_citation(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    document = CORPUS_DOCUMENTS[0]
    _stub_search(
        monkeypatch,
        [_hit(document.object_name, f"Chunk {n}.") for n in range(3)],
    )
    result = research.search_benefit_program_corpus(
        question="Anything", tool_context=tool_context
    )
    assert result["citations"] == [document.citation]
    assert len(result["data"]["passages"]) == 3


def test_no_more_than_max_passages_come_back(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    _stub_search(
        monkeypatch,
        [
            _hit(document.object_name, f"Chunk from {document.document_id}.")
            for document in CORPUS_DOCUMENTS
        ],
    )
    result = research.search_benefit_program_corpus(
        question="Anything", tool_context=tool_context
    )
    assert len(result["data"]["passages"]) == search_config.MAX_PASSAGES


def test_a_very_long_chunk_is_truncated(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    document = CORPUS_DOCUMENTS[0]
    _stub_search(monkeypatch, [_hit(document.object_name, "x" * 10_000)])
    result = research.search_benefit_program_corpus(
        question="Anything", tool_context=tool_context
    )
    passage = result["data"]["passages"][0]["passage"]
    assert len(passage) == search_config.MAX_PASSAGE_CHARS


def test_an_empty_result_tells_the_agent_not_to_answer_from_memory(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    """Success with nothing found is the case where a model is most tempted to
    fill the gap itself, so the note has to be in the result, not only in the
    prompt."""
    _stub_search(monkeypatch, [])
    result = research.search_benefit_program_corpus(
        question="Does Medi-Cal cover acupuncture in Alpine County?",
        tool_context=tool_context,
    )
    assert result["status"] == "success"
    assert result["data"]["passages"] == []
    assert result["citations"] == []
    assert result["notes"], "An empty search must carry guidance, not just silence."
    assert "not answer from memory" in " ".join(result["notes"])


def test_the_request_asks_for_chunks_and_carries_a_deadline(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    """Chunk mode is what makes document_metadata.uri available; without it
    there is no join key and every hit would be dropped as unattributable."""
    captured = _stub_search(monkeypatch, [])
    research.search_benefit_program_corpus(
        question="Anything", tool_context=tool_context
    )
    request = captured["request"]
    assert request.serving_config == SERVING_CONFIG
    assert request.content_search_spec.search_result_mode.name == "CHUNKS"
    assert request.page_size >= search_config.MAX_PASSAGES
    assert captured["timeout"] == search_config.SEARCH_TIMEOUT_SECONDS


# --- Endpoint selection -----------------------------------------------------


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("us", "us-discoveryengine.googleapis.com"),
        ("eu", "eu-discoveryengine.googleapis.com"),
        ("global", None),
    ],
)
def test_a_regional_data_store_gets_its_regional_endpoint(
    location: str, expected: str | None
) -> None:
    """A regional resource asked for on the global endpoint returns NOT_FOUND,
    which reads like an empty corpus rather than like a misconfiguration."""
    name = f"projects/p/locations/{location}/collections/c/engines/e"
    assert search_config.api_endpoint(name) == expected


def test_an_unparseable_resource_name_falls_back_to_the_default_endpoint() -> None:
    assert search_config.api_endpoint("not-a-resource-name") is None


# --- The table the programs field is joined against -------------------------


def test_document_by_id_and_the_table_agree() -> None:
    for document in CORPUS_DOCUMENTS:
        assert document_by_id(document.document_id) is document
    assert document_by_id("no-such-document") is None


# --- What the trace is allowed to say ---------------------------------------


def test_the_retrieval_span_measures_the_round_trip_without_quoting_the_question(
    tool_context: ToolContext, monkeypatch: pytest.MonkeyPatch, configured: None
) -> None:
    """ADK's ``execute_tool`` span covers the whole call; this one separates the
    network round trip from the filtering around it.

    The negative half is the point. Content capture is off everywhere else in
    this deployment, and a custom span putting the query back into the trace
    would quietly undo that -- so the length goes in the attribute and the words
    do not. ``passage_count`` is asserted because it is only known after the
    pager has been walked, and an earlier draft set it after the ``with`` block,
    where the span has already ended and the attribute goes nowhere.
    """
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(spans, "_tracer", provider.get_tracer(__name__))

    document = CORPUS_DOCUMENTS[0]
    _stub_search(monkeypatch, [_hit(document.object_name, "Some published text.")])
    question = "Does Maria Gonzalez qualify for Medi-Cal?"

    research.search_benefit_program_corpus(question=question, tool_context=tool_context)

    (recorded,) = memory.get_finished_spans()
    assert recorded.name == "search.retrieve"
    assert recorded.attributes["question_length"] == len(question)
    assert recorded.attributes["passage_count"] == 1
    assert "Maria" not in str(recorded.attributes)
