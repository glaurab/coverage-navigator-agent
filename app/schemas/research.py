"""Payload models for grounded retrieval from the benefit-program corpus."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CorpusPassage(BaseModel):
    """One passage the index matched, with the document it came from."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(description="1 for the best match.")
    document_id: str
    title: str
    publisher: str
    source_url: str
    passage: str = Field(
        description=(
            "The matched text, as published. Never paraphrased on the way "
            "here -- the agent quotes or summarises it, and it has to be able "
            "to see what it is summarising."
        )
    )


class CorpusSearchResult(BaseModel):
    """What a corpus search found."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(description="The question as it was searched.")
    passages: list[CorpusPassage]
    documents_indexed: int = Field(
        description=(
            "How many documents the corpus holds in total. Present so that an "
            "empty result reads as 'not in these fourteen documents' rather "
            "than as 'no such rule exists'."
        )
    )
