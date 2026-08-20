"""The post-turn memory write: what gets remembered, scrubbed, and dispatched.

Three decisions, in the order they apply to a turn.

**Only this invocation's events, and only their prose.** ADK's
``add_session_to_memory()`` re-ships the whole session every turn, which costs
more each time and re-offers the same text to the extractor over and over. This
sends the delta, through ``add_events_to_memory``. It also drops every function
call and function response on the way: those carry the structured case record --
income figures, immigration status, the FPL assessment -- which by design lives
in the session and not in memory. That split is declared, once, in
``deployment/terraform/single-project/memory.tf``.

**Scrubbed before it leaves the process.** What survives the filter is what the
person typed and what the agent said back, and that is exactly where a phone
number or a date of birth turns up unasked-for. Memory Bank's topic
configuration says what may be *kept*; it does not redact what it is *sent*.
:mod:`app.privacy.redaction` runs first, on a copy -- the session's own events
are never modified, because they are the record of what actually happened.

**Dispatched, not awaited.** The callback enqueues and returns. It never awaits
a network call and never touches ``callback_context.state``: a state write in a
callback makes ADK emit an event with actions and no content, which
``agents-cli eval run`` rejects outright, so a memory feature written the
obvious way takes the whole eval suite down with it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from google.adk.agents.callback_context import CallbackContext
from google.adk.events.event import Event
from google.genai import types

from app.memory.queue import BackgroundWriteQueue
from app.observability.spans import carrier, span
from app.privacy.redaction import redact

logger = logging.getLogger(__name__)

MEMORY_QUEUE = BackgroundWriteQueue(name="memory-write")
"""Process-wide queue for memory writes. One per container, shared by every
conversation it serves -- which is what makes the bound meaningful."""

_memory_service_missing = False
"""Set once when ADK reports no memory service, and then honoured.

Absent locally, under ``agents-cli eval``, and in any test that builds a runner
without one -- and absent for the whole process when it is absent at all. Left
unhandled it would queue and retry a write on every single turn and log a stack
trace each time, which is how a working local setup starts looking broken."""


def memorable_events(events: Sequence[Event], invocation_id: str) -> list[Event]:
    """Select and clean the events of one turn for the memory extractor.

    Args:
        events: The session's events, oldest first.
        invocation_id: Identifier of the turn to extract.

    Returns:
        New events carrying only redacted prose, in order. Empty when the turn
        said nothing worth remembering -- a tool-only turn, or a turn whose
        entire text was identifiers.
    """
    selected: list[Event] = []
    for event in events:
        if event.invocation_id != invocation_id or event.content is None:
            continue

        parts: list[types.Part] = []
        for part in event.content.parts or ():
            # Tool traffic is deliberately excluded, not accidentally missed:
            # the structured record it carries belongs to the session.
            if part.function_call is not None or part.function_response is not None:
                continue
            # Thoughts are the model reasoning with itself. Persisting them
            # would have Memory Bank extract facts from a draft the agent may
            # have gone on to reject.
            if part.thought or not part.text:
                continue
            with span("redact", target="memory_write"):
                cleaned = redact(part.text)
            if cleaned.counts:
                logger.info(
                    "redacted before memory write",
                    extra={
                        "record": "memory_redaction",
                        "categories": dict(cleaned.counts),
                    },
                )
            if cleaned.text.strip():
                parts.append(types.Part(text=cleaned.text))

        if not parts:
            continue
        selected.append(
            Event(
                invocation_id=event.invocation_id,
                author=event.author,
                branch=event.branch,
                timestamp=event.timestamp,
                content=types.Content(role=event.content.role, parts=parts),
            )
        )
    return selected


def remember_turn(callback_context: CallbackContext) -> None:
    """Queue this turn for memory generation. Returns without waiting.

    Wired as ``after_agent_callback`` on the root agent, so it fires once per
    invocation rather than once per sub-agent.

    Args:
        callback_context: The finishing invocation's context.

    Returns:
        None, always -- returning content here would replace the agent's reply.
    """
    if _memory_service_missing:
        return

    session = callback_context.session
    events = memorable_events(session.events, callback_context.invocation_id)
    if not events:
        return

    # Captured here, on the request's task, because by the time a worker picks
    # this item up the request's context is gone -- and a memory.write span
    # with no parent is an orphan in Cloud Trace, unattached to the
    # conversation that caused it.
    trace_context = carrier()

    async def write() -> None:
        global _memory_service_missing
        with span(
            "memory.write",
            context=trace_context,
            event_count=len(events),
            invocation_id=callback_context.invocation_id,
        ):
            try:
                await callback_context.add_events_to_memory(events=events)
            except ValueError:
                # ADK's own signal for "no memory service on this runner". Not
                # transient, so retrying it three times would only slow down
                # discovering that.
                _memory_service_missing = True
                logger.info("no memory service configured; turns will not be persisted")

    MEMORY_QUEUE.submit(write, label=f"turn:{callback_context.invocation_id}")


__all__ = ["MEMORY_QUEUE", "memorable_events", "remember_turn"]
