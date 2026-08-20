"""In-session history compaction, and the measurement that proves it worked.

A screening conversation is long and repetitive by nature: household size, ages,
county, income basis and the questions already asked get re-sent on every turn
for the whole conversation. Compaction replaces a run of old events with one
summary, so turn thirty pays for a paragraph instead of for turn one through
twenty.

This is the *in-session* half of the context story. The cross-session half is
Memory Bank (:mod:`app.memory.writer`), and the two are not interchangeable:
compaction shortens the conversation you are in, memory carries a handful of
facts into the next one. Compaction keeps the case detail because it stays
inside the session's trust boundary; memory deliberately does not.

Two things are customised.

**The prompt.** The stock summariser is asked for "key decisions and information
obtained", which for this agent is not specific enough: it will happily drop the
income *basis* while keeping the income, or keep an eligibility result while
losing the guideline year that produced it. Those omissions are how a compacted
conversation ends up confidently wrong. The template below names what must
survive.

**The measurement.** :class:`MeasuredSummarizer` logs the token count going in
and coming out of each compaction, so the claim "compaction reduces context" is
a number in the logs rather than an assertion in a README.
"""

from __future__ import annotations

import logging
from typing import Final

from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events.event import Event

logger = logging.getLogger(__name__)

COMPACTION_PROMPT: Final = (
    "You are compacting the history of a health-coverage screening conversation "
    "so it can continue in less context. Write a summary that the assistant can "
    "read instead of the original turns and lose nothing it needs.\n\n"
    "State the language the person is writing in, on the first line.\n\n"
    "Preserve exactly, and never paraphrase into something vaguer:\n"
    "- the household as recorded: size, member ages, county, tax filing status, "
    "immigration status summary, pregnancy and current-coverage flags;\n"
    "- income as recorded, including whether the annual figure was reported "
    "directly or extrapolated from monthly amounts -- the basis changes the "
    "result and is the first thing a summary drops;\n"
    "- any FPL percentage or eligibility finding, together with the guideline "
    "year and the program it applies to. A percentage without its year is "
    "unusable;\n"
    "- every citation the researcher gave, with its source, in the form it was "
    "given. Do not renumber or shorten them;\n"
    "- deadlines and dates the person was told;\n"
    "- what the person asked not to be asked again, and anything they declined "
    "to answer;\n"
    "- the exact names of tools that were called;\n"
    "- where the conversation had got to, and what is still open.\n\n"
    "If a fact was uncertain in the original, keep it uncertain. Do not resolve "
    "an ambiguity the conversation did not resolve.\n\n"
    "{conversation_history}"
)

COMPACTION_INTERVAL: Final = 8
"""User turns between compactions.

Eight is a whole intake exchange -- household, income, and the clarifying
questions those provoke -- so a summary lands on a coherent stretch rather than
mid-question."""

COMPACTION_OVERLAP: Final = 2
"""Invocations re-included from the end of the previous compacted range.

Without overlap, the two turns either side of a boundary lose the thread between
them: a summary ending "asked about the income basis" followed by raw events
starting "yes, monthly" reads as an answer to nothing."""

COMPACTION_TOKEN_THRESHOLD: Final = 120_000
"""Prompt size that triggers a compaction regardless of turn count.

Well under any model window here -- this is a cost trigger, not a capacity one.
Past roughly this size the conversation is re-sending the same household facts
on every turn and paying for them each time. Also comfortably above anything an
eval case reaches, which matters: a compaction event carries actions and no
content, the shape ``agents-cli eval run`` rejects, so the trigger must stay far
away from the sizes evals run at."""

COMPACTION_EVENT_RETENTION: Final = 20
"""Raw events kept uncompacted after a token-triggered compaction, so the most
recent exchange is always available verbatim rather than through a summary."""


class MeasuredSummarizer(LlmEventSummarizer):
    """The stock LLM summariser, with the size of each compaction logged.

    Overrides nothing about how summarising works. It reads the usage metadata
    the summarisation call already reports and turns it into one log line, so
    the effect of compaction is observable in production instead of inferred.
    """

    async def maybe_summarize_events(self, *, events: list[Event]) -> Event | None:
        """Summarise a run of events and record how much context it saved.

        Args:
            events: The events to compact, oldest first.

        Returns:
            The compaction event, or None if the summariser produced nothing.
        """
        summary = await super().maybe_summarize_events(events=events)
        if summary is None:
            return None

        usage = summary.usage_metadata
        before = getattr(usage, "prompt_token_count", None) or 0
        after = getattr(usage, "candidates_token_count", None) or 0
        logger.info(
            "compacted session history",
            extra={
                "events_compacted": len(events),
                "tokens_before": before,
                "tokens_after": after,
                "tokens_saved": max(before - after, 0),
                "ratio": round(after / before, 3) if before else None,
            },
        )
        return summary


__all__ = [
    "COMPACTION_EVENT_RETENTION",
    "COMPACTION_INTERVAL",
    "COMPACTION_OVERLAP",
    "COMPACTION_PROMPT",
    "COMPACTION_TOKEN_THRESHOLD",
    "MeasuredSummarizer",
]
