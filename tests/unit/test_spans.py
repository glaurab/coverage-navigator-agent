"""The span helper: that it records, and that it never becomes the failure.

Custom spans are the kind of code that gets written once, works, and then quietly
breaks a request eighteen months later because an attribute value was a type OTel
would not take. So the tests here are mostly about the *edges* rather than the
happy path: a ``None`` attribute, an unrepresentable one, an exception thrown
inside the block, and the background-work hop where the parent context has to be
carried by hand or the span shows up in Cloud Trace as an orphan.

The one content rule -- nothing a person said goes in a span attribute -- cannot
be enforced by a test on this module, because it is a rule about call sites. What
is checked instead is at the call sites themselves, in ``test_research_tool.py``
and ``test_memory_writer.py``.

These tests install a real ``TracerProvider`` with an in-memory exporter and read
the finished spans back. Mocking ``start_as_current_span`` would pass while the
context propagation, which is the part that is actually easy to get wrong, was
broken.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability import spans as spans_module
from app.observability.spans import add_event, carrier, set_attributes, span


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """A real tracer writing into memory, swapped in for the module's tracer.

    The module holds its tracer from import time, so the provider is patched
    onto the module rather than installed globally -- ``set_tracer_provider``
    is a once-per-process call and hijacking it here would leak into every
    other test in the run.
    """
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(spans_module, "_tracer", provider.get_tracer(__name__))
    yield memory
    memory.clear()


def _finished(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return list(exporter.get_finished_spans())


def _attributes(recorded: ReadableSpan | Event) -> dict[str, Any]:
    """Attributes as a plain dict.

    Both spans and events type theirs as optional, so ``"x" not in ...`` does
    not type-check against them -- and an absent attribute is half of what is
    being asserted here.
    """
    return dict(recorded.attributes or {})


def test_a_span_is_recorded_with_its_attributes(
    exporter: InMemorySpanExporter,
) -> None:
    with span("search.retrieve", page_size=12, question_length=48):
        pass

    (recorded,) = _finished(exporter)
    assert recorded.name == "search.retrieve"
    assert _attributes(recorded)["page_size"] == 12
    assert _attributes(recorded)["question_length"] == 48


def test_the_span_is_yielded_so_attributes_can_be_added_from_inside(
    exporter: InMemorySpanExporter,
) -> None:
    """``passage_count`` is only known after the call returns, and setting it
    after the ``with`` block would set it on an ended span."""
    with span("search.retrieve") as current:
        current.set_attribute("passage_count", 3)

    (recorded,) = _finished(exporter)
    assert _attributes(recorded)["passage_count"] == 3


def test_a_none_attribute_is_absent_rather_than_the_word_none(
    exporter: InMemorySpanExporter,
) -> None:
    with span("redact", target="memory_write", error_code=None):
        pass

    (recorded,) = _finished(exporter)
    assert _attributes(recorded)["target"] == "memory_write"
    assert "error_code" not in _attributes(recorded)


def test_a_list_attribute_survives_as_strings(
    exporter: InMemorySpanExporter,
) -> None:
    """``redact.categories`` is a sorted list of category names."""
    with span("redact") as current:
        set_attributes(current, {"redact.categories": ["email", "phone"]})

    (recorded,) = _finished(exporter)
    assert _attributes(recorded)["redact.categories"] == ("email", "phone")


def test_a_mapping_attribute_is_flattened(exporter: InMemorySpanExporter) -> None:
    """OTel takes no nested values, and a stringified dict is not queryable."""
    with span("redact") as current:
        set_attributes(current, {"categories": {"email": 2, "name": 1}})

    (recorded,) = _finished(exporter)
    assert _attributes(recorded)["categories.email"] == 2
    assert _attributes(recorded)["categories.name"] == 1


def test_an_unrepresentable_attribute_is_stringified_not_dropped(
    exporter: InMemorySpanExporter,
) -> None:
    class Opaque:
        def __str__(self) -> str:
            return "opaque"

    with span("redact", thing=Opaque()):
        pass

    (recorded,) = _finished(exporter)
    assert _attributes(recorded)["thing"] == "opaque"


def test_an_exception_in_the_block_is_recorded_and_re_raised(
    exporter: InMemorySpanExporter,
) -> None:
    """Telemetry that swallowed the error would be telemetry changing behaviour."""
    with pytest.raises(ValueError, match="boom"), span("memory.write"):
        raise ValueError("boom")

    (recorded,) = _finished(exporter)
    assert recorded.status.status_code is trace.StatusCode.ERROR
    assert recorded.events[0].name == "exception"


def test_the_block_still_runs_when_tracing_is_not_configured() -> None:
    """No provider is installed in a unit-test process, and the retrieval tool
    still has to retrieve."""
    ran = False
    with span("search.retrieve", page_size=1) as current:
        ran = True
        current.set_attribute("passage_count", 0)  # must not raise

    assert ran


def test_a_broken_tracer_does_not_take_the_caller_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        def start_as_current_span(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("no exporter")

    monkeypatch.setattr(spans_module, "_tracer", Broken())

    ran = False
    with span("redact") as current:
        ran = True

    assert ran
    assert current is trace.INVALID_SPAN


def test_background_work_re_enters_the_trace_it_came_from(
    exporter: InMemorySpanExporter,
) -> None:
    """The memory write happens after the reply was sent, on another task. Without
    the carried context this span is a root, and nothing in Cloud Trace connects
    it to the conversation that caused it."""
    with span("invoke_agent"):
        held = carrier()

    # Deliberately outside the ``with``: by now the ambient context is gone,
    # which is exactly the situation the memory queue is in.
    with span("memory.write", context=held, event_count=2):
        pass

    parent, child = _finished(exporter)
    assert child.name == "memory.write"
    assert child.parent is not None
    assert child.parent.span_id == parent.context.span_id
    assert child.context.trace_id == parent.context.trace_id


def test_without_a_carried_context_the_background_span_is_an_orphan(
    exporter: InMemorySpanExporter,
) -> None:
    """The bug the ``context`` argument exists to prevent, pinned so nobody
    'simplifies' the carrier away."""
    with span("invoke_agent"):
        pass
    with span("memory.write"):
        pass

    parent, child = _finished(exporter)
    assert child.parent is None
    assert child.context.trace_id != parent.context.trace_id


def test_an_event_lands_on_the_active_span(exporter: InMemorySpanExporter) -> None:
    with span("execute_tool"):
        add_event("tool.outcome", tool="assess_federal_poverty_level", latency_ms=12)

    (recorded,) = _finished(exporter)
    (event,) = recorded.events
    assert event.name == "tool.outcome"
    assert _attributes(event)["tool"] == "assess_federal_poverty_level"
    assert _attributes(event)["latency_ms"] == 12


def test_an_event_drops_values_otel_cannot_hold(
    exporter: InMemorySpanExporter,
) -> None:
    """Events take scalars. A dict here would raise inside OTel and be swallowed,
    losing the whole event rather than one field."""
    with span("execute_tool"):
        add_event("tool.outcome", tool="x", error_code=None, summary={"a": 1})

    (recorded,) = _finished(exporter)
    (event,) = recorded.events
    assert _attributes(event)["tool"] == "x"
    assert "error_code" not in _attributes(event)
    assert "summary" not in _attributes(event)


def test_an_event_with_no_span_is_a_no_op() -> None:
    """The plugins call this on every tool call, including in tests and in the
    eval runner, where nothing is recording."""
    add_event("tool.intent", tool="record_household_profile")
