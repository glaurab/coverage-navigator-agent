"""What crosses from a session into Memory Bank, and what must not.

The design this pins is a boundary, not a feature. The session holds the case:
household composition, income, immigration status, the FPL assessment, the
eligibility findings. Memory holds the thin continuity layer that makes a second
conversation cheaper than the first. Every test here is a way that boundary
leaks -- tool traffic carrying the structured record, a model thought carrying a
conclusion the agent went on to reject, free text carrying a phone number
nothing asked for, another turn's events riding along on this turn's write.

Two of these are load-bearing beyond privacy:

``remember_turn`` must never touch ``callback_context.state``. A state write in
a callback makes ADK emit an event with actions and no content, and
``agents-cli eval run`` rejects that outright with "Malformed agent event". The
context stub below raises on any state access, so the eval suite cannot be taken
down by a one-line convenience added here later.

``remember_turn`` must not mutate the session's events. They are the record of
what actually happened, and the redactor runs on a copy.

The context is a stub rather than a real ``CallbackContext``. Building a real
one needs an ``InvocationContext``, a runner and a session service, none of
which are the thing under test -- and a stub is what lets ``state`` be a
tripwire.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from google.adk.events.event import Event
from google.genai import types
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from app.memory import writer
from app.memory.queue import BackgroundWriteQueue
from app.memory.writer import memorable_events, remember_turn
from app.observability import spans

TURN = "inv-current"
OTHER_TURN = "inv-previous"


def _event(
    author: str,
    *parts: types.Part,
    invocation_id: str = TURN,
    role: str | None = None,
) -> Event:
    return Event(
        invocation_id=invocation_id,
        author=author,
        content=types.Content(
            role=role or ("user" if author == "user" else "model"),
            parts=list(parts),
        ),
    )


def _texts(events: list[Event]) -> list[str]:
    return [
        part.text or ""
        for event in events
        for part in (event.content.parts or ())
        if event.content is not None
    ]


class _Context:
    """The three attributes ``remember_turn`` is allowed to use, and a tripwire."""

    def __init__(self, events: list[Event], invocation_id: str = TURN) -> None:
        self.session = _Session(events)
        self.invocation_id = invocation_id
        self.written: list[list[Event]] = []
        self.raise_on_write: Exception | None = None

    @property
    def state(self) -> Any:  # pragma: no cover - the assertion is the point
        raise AssertionError(
            "remember_turn touched state; that emits a content-less event and "
            "agents-cli eval run rejects it"
        )

    async def add_events_to_memory(
        self, *, events: list[Event], custom_metadata: dict[str, Any] | None = None
    ) -> None:
        if self.raise_on_write is not None:
            raise self.raise_on_write
        self.written.append(events)


class _Session:
    def __init__(self, events: list[Event]) -> None:
        self.events = events


@pytest.fixture(autouse=True)
def isolated_queue(monkeypatch: pytest.MonkeyPatch) -> BackgroundWriteQueue:
    """A fresh queue and a cleared latch per test.

    Both are process-wide singletons in production, which is right there and
    wrong in a test suite: cumulative counters and a latch set by one test would
    make the next test's result depend on the order they ran in.
    """
    queue = BackgroundWriteQueue(name="test-memory-write", backoff_seconds=0.0)
    monkeypatch.setattr(writer, "MEMORY_QUEUE", queue)
    monkeypatch.setattr(writer, "_memory_service_missing", False)
    return queue


# --- Selection -----------------------------------------------------------------


def test_prose_from_both_sides_of_the_turn_is_kept_in_order() -> None:
    """Continuity needs the question as well as the answer."""
    events = [
        _event("user", types.Part(text="Can you check Medi-Cal for me?")),
        _event(
            "coverage_navigator_coordinator", types.Part(text="Yes -- let's start.")
        ),
    ]
    assert _texts(memorable_events(events, TURN)) == [
        "Can you check Medi-Cal for me?",
        "Yes -- let's start.",
    ]


def test_tool_traffic_never_reaches_the_extractor() -> None:
    """The structured case record stays in the session. This is the boundary.

    A function response here carries the income figures and the eligibility
    finding. Memory Bank's topics say those must not be kept -- but a topic
    filters an extractor's output, and the cheapest way to be sure is not to
    send them.
    """
    events = [
        _event(
            "household_intake_agent",
            types.Part(
                function_call=types.FunctionCall(
                    name="record_income_details",
                    args={"annual_income_usd": 30000},
                )
            ),
        ),
        _event(
            "household_intake_agent",
            types.Part(
                function_response=types.FunctionResponse(
                    name="record_income_details",
                    response={"annual_income_usd": 30000, "fpl_percentage": 138.0},
                )
            ),
        ),
    ]
    assert memorable_events(events, TURN) == []


def test_a_mixed_event_keeps_its_prose_and_drops_its_tool_part() -> None:
    """One event, two parts. Selection is per part, not per event."""
    events = [
        _event(
            "household_intake_agent",
            types.Part(text="Recording that now."),
            types.Part(
                function_call=types.FunctionCall(
                    name="record_household_profile", args={"household_size": 3}
                )
            ),
        )
    ]
    assert _texts(memorable_events(events, TURN)) == ["Recording that now."]


def test_model_thoughts_are_not_remembered() -> None:
    """A thought is a draft. Extracting facts from one persists a rejected idea."""
    events = [
        _event(
            "eligibility_screener_agent",
            types.Part(text="Maybe they are over the limit?", thought=True),
            types.Part(text="You look likely to qualify."),
        )
    ]
    assert _texts(memorable_events(events, TURN)) == ["You look likely to qualify."]


def test_only_this_turn_is_written() -> None:
    """``add_events_to_memory`` takes a delta; the rest of the session is not it.

    Re-sending the whole session every turn costs more each turn and re-offers
    the same text to the extractor, which is how one remark becomes five
    memories.
    """
    events = [
        _event("user", types.Part(text="Old question."), invocation_id=OTHER_TURN),
        _event("user", types.Part(text="New question.")),
    ]
    assert _texts(memorable_events(events, TURN)) == ["New question."]


def test_content_less_events_are_skipped() -> None:
    """Compaction and state-delta events have actions and no content."""
    events = [
        Event(invocation_id=TURN, author="coverage_navigator_coordinator"),
        _event("user", types.Part(text="Still here.")),
    ]
    assert _texts(memorable_events(events, TURN)) == ["Still here."]


def test_whitespace_only_text_is_dropped() -> None:
    """An empty part is not a memory; it is an event the extractor would bill for."""
    events = [_event("user", types.Part(text="   \n  "))]
    assert memorable_events(events, TURN) == []


def test_authorship_and_branch_survive_the_copy() -> None:
    """Which agent said it is part of what makes the transcript readable later."""
    original = _event("program_researcher_agent", types.Part(text="Two programs fit."))
    original.branch = "coverage_navigator_coordinator.program_researcher_agent"

    (copied,) = memorable_events([original], TURN)
    assert copied.author == "program_researcher_agent"
    assert copied.branch == original.branch
    assert copied.invocation_id == TURN
    assert copied.content is not None
    assert copied.content.role == "model"


# --- Redaction -----------------------------------------------------------------


def test_identifiers_are_stripped_on_the_way_out() -> None:
    """Topics govern what is kept; nothing but this governs what is sent."""
    events = [
        _event(
            "user",
            types.Part(
                text="My name is Maria Gonzalez, DOB 03/12/1985, call 559-555-0142."
            ),
        )
    ]
    (written,) = _texts(memorable_events(events, TURN))
    assert "Maria" not in written
    assert "03/12/1985" not in written
    assert "559-555-0142" not in written
    assert written.count("[redacted:") == 3


def test_the_session_events_are_not_modified() -> None:
    """They are the record of what happened. The redactor works on a copy."""
    said = "I'm Maria Gonzalez and my number is 559-555-0142."
    original = _event("user", types.Part(text=said))

    (copied,) = memorable_events([original], TURN)

    assert original.content is not None
    assert original.content.parts is not None
    assert original.content.parts[0].text == said
    assert copied is not original
    assert copied.content is not original.content


def test_the_agents_own_words_are_redacted_too() -> None:
    """The reply repeats back what the person said, identifiers included."""
    events = [
        _event(
            "household_intake_agent",
            types.Part(text="Thanks -- I have you at 1234 South Main Street, 93721."),
        )
    ]
    (written,) = _texts(memorable_events(events, TURN))
    assert "1234 South Main Street" not in written
    assert "[redacted:address]" in written


def test_an_unlabelled_name_gets_through_and_the_topic_catches_it() -> None:
    """The documented limit of a regex redactor, pinned rather than hoped about.

    "Thanks Maria" has nothing marking Maria as a name, and no pattern for "this
    capitalised word is a person" leaves Medi-Cal, Imperial County and Covered
    California standing. So this layer misses it, by design -- and the reason
    that is tolerable is that it is not the only layer: the Memory Bank topic in
    ``deployment/terraform/single-project/memory.tf`` names names first in its
    deny-list, so what gets through here still does not get stored.

    If this test ever starts failing because the name rule was widened, check
    what else the wider rule eats before deleting it.
    """
    events = [_event("household_intake_agent", types.Part(text="Thanks Maria."))]
    assert _texts(memorable_events(events, TURN)) == ["Thanks Maria."]


def test_deadlines_and_program_names_survive() -> None:
    """The continuity worth having, kept verbatim.

    Guarded here and not only in the redactor's own tests, because this is the
    path where over-redaction would actually cost someone something: a memory
    that says a person was told about ``[redacted:dob]`` is worse than no memory.
    """
    text = "You're likely eligible for Medi-Cal; open enrollment ends January 31, 2026."
    events = [_event("coverage_navigator_coordinator", types.Part(text=text))]
    assert _texts(memorable_events(events, TURN)) == [text]


# --- Dispatch ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_write_happens_off_the_callback(
    isolated_queue: BackgroundWriteQueue,
) -> None:
    """The callback returns before the network call, and returns nothing.

    Returning content from ``after_agent_callback`` would replace the agent's
    reply with it, so ``None`` is not a detail.
    """
    context = _Context([_event("user", types.Part(text="Hello again."))])

    assert remember_turn(context) is None  # type: ignore[arg-type]
    assert context.written == [], "the callback awaited the write"

    assert await isolated_queue.drain(timeout=5.0)
    assert len(context.written) == 1
    assert _texts(context.written[0]) == ["Hello again."]
    await isolated_queue.aclose()


@pytest.mark.asyncio
async def test_a_turn_with_nothing_to_remember_queues_nothing(
    isolated_queue: BackgroundWriteQueue,
) -> None:
    """A tool-only turn should not cost a Memory Bank extraction."""
    context = _Context(
        [
            _event(
                "submission_agent",
                types.Part(
                    function_response=types.FunctionResponse(
                        name="submit_benefit_application_package", response={"ok": True}
                    )
                ),
            )
        ]
    )

    remember_turn(context)  # type: ignore[arg-type]
    assert isolated_queue.stats.submitted == 0
    assert context.written == []


@pytest.mark.asyncio
async def test_no_memory_service_is_noticed_once_and_then_believed(
    isolated_queue: BackgroundWriteQueue,
) -> None:
    """Local runs and evals have no memory service. That is not an error state.

    ADK raises ``ValueError`` for it. Retried like a transient failure it would
    be three stack traces per turn, on every turn, for the rest of the process
    -- which is how a working local setup starts looking broken.
    """
    context = _Context([_event("user", types.Part(text="Hello."))])
    context.raise_on_write = ValueError("Memory service is not available.")

    remember_turn(context)  # type: ignore[arg-type]
    assert await isolated_queue.drain(timeout=5.0)

    assert writer._memory_service_missing is True
    assert isolated_queue.stats.failed == 0, "a missing service is not a failure"
    assert isolated_queue.stats.retried == 0, "a missing service is not transient"

    # Every later turn is a no-op, not another attempt.
    remember_turn(context)  # type: ignore[arg-type]
    assert isolated_queue.stats.submitted == 1
    await isolated_queue.aclose()


@pytest.mark.asyncio
async def test_a_real_write_failure_is_still_retried(
    isolated_queue: BackgroundWriteQueue,
) -> None:
    """The latch is for ``ValueError`` only; a timeout is a transient error."""
    context = _Context([_event("user", types.Part(text="Hello."))])
    context.raise_on_write = TimeoutError("deadline exceeded")

    remember_turn(context)  # type: ignore[arg-type]
    assert await isolated_queue.drain(timeout=5.0)

    assert isolated_queue.stats.retried == 2
    assert isolated_queue.stats.failed == 1
    assert writer._memory_service_missing is False
    await isolated_queue.aclose()


def test_the_callback_is_safe_without_an_event_loop() -> None:
    """Called from a synchronous runner, it drops the write rather than raising."""
    context = _Context([_event("user", types.Part(text="Hello."))])
    assert remember_turn(context) is None  # type: ignore[arg-type]
    assert context.written == []


def test_the_callback_is_wired_where_it_fires_once_per_turn() -> None:
    """On the root agent, not on each sub-agent.

    Seven agents each writing the same turn is seven extractions of one
    conversation, and Memory Bank charges for each.
    """
    from app.agent import root_agent

    assert root_agent.after_agent_callback is remember_turn
    assert asyncio.iscoroutinefunction(remember_turn) is False


# --- What the trace is allowed to say ---------------------------------------


@pytest.mark.asyncio
async def test_the_background_write_stays_inside_the_conversations_trace(
    isolated_queue: BackgroundWriteQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This write happens after the reply was sent, on a worker task.

    The context has to be captured on the callback and carried, because by the
    time the worker picks the item up the request's context is gone -- and an
    uncarried span appears in Cloud Trace as a root with no parent, unattached
    to the conversation that caused it, which is worse than no span because it
    looks like unexplained background activity.

    The redaction span is checked in the same place for the negative half: the
    text being redacted is the whole point of the memory write, and none of it
    may show up as an attribute.
    """
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(spans, "_tracer", provider.get_tracer(__name__))

    context = _Context(
        [_event("user", types.Part(text="My name is Maria and I live in Fresno."))]
    )

    with spans.span("invoke_agent"):
        remember_turn(context)  # type: ignore[arg-type]
    assert await isolated_queue.drain(timeout=5.0)
    await isolated_queue.aclose()

    by_name = {recorded.name: recorded for recorded in memory.get_finished_spans()}
    turn = by_name["invoke_agent"]
    write = by_name["memory.write"]

    assert write.parent is not None
    assert write.parent.span_id == turn.context.span_id
    assert write.attributes["invocation_id"] == TURN
    assert write.attributes["event_count"] == 1
    assert "Maria" not in str(by_name["redact"].attributes)
