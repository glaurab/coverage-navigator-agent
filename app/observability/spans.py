"""Custom spans, and the rule about what may go inside one.

ADK traces itself: ``invoke_workflow`` wraps ``invoke_agent`` wraps ``call_llm``
and ``execute_tool``. Three things it cannot see are added here.

* ``search.retrieve`` -- the corpus query inside the retrieval tool. ADK's
  ``execute_tool`` span covers the whole call; this one separates the network
  round trip to Agent Platform Search from the filtering and citation work
  around it, which is the distinction you need when a research turn is slow.
* ``redact`` -- the redaction pass. It runs on the memory path and on the
  telemetry upload path, and it is pure CPU over model-sized text, so "is
  redaction the reason this is slow" is a question worth being able to answer
  with a number.
* ``memory.write`` -- the Memory Bank write, which happens *after* the reply was
  sent, on a background worker. Without an explicitly propagated context that
  span has no parent and appears in Cloud Trace as an orphan, unattached to the
  conversation that caused it. :func:`carrier` and the ``context`` argument
  exist for exactly that hop.

**Nothing that a person said goes in a span attribute.** Not the query, not the
passage text, not the summary being remembered. Counts, categories, durations,
identifiers and booleans are the vocabulary. That is not a general OTel rule --
it is this agent's rule, because content capture is turned off everywhere else
(``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT``) and a custom
span putting the query back in the trace would quietly undo that.

**Nothing here may raise into the caller.** Telemetry that breaks a screening is
worse than telemetry that is missing, so :func:`span` swallows its own failures
and lets the body's exceptions through unchanged.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator, Mapping
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace

logger = logging.getLogger(__name__)

TRACER_NAME = "coverage-navigator-agent"

_tracer = trace.get_tracer(TRACER_NAME)


@contextlib.contextmanager
def span(
    name: str,
    *,
    context: otel_context.Context | None = None,
    **attributes: Any,
) -> Iterator[trace.Span]:
    """Run a block inside a span, or run it anyway if tracing is unavailable.

    Args:
        name: Span name. Use the dotted names above rather than inventing one
            per call site, or the traces stop being comparable across requests.
        context: Parent context, for work that has left the request's task.
            Omit it on the request path, where the ambient context is correct.
        **attributes: Span attributes. Content-free -- see the module docstring.
            ``None`` values are dropped rather than stringified, so an absent
            value is absent instead of the word "None".

    Yields:
        The started span, or a non-recording span if tracing is not configured.
        Either way the block runs, so no caller needs to check.
    """
    try:
        started = _tracer.start_as_current_span(name, context=context)
    except Exception:  # pragma: no cover - only if the SDK itself is broken
        logger.debug("could not start span %s", name, exc_info=True)
        yield trace.INVALID_SPAN
        return

    with started as current:
        set_attributes(current, attributes)
        try:
            yield current
        except Exception as exc:
            # Record it and re-raise: the caller's error handling is the
            # caller's, and a span that swallowed the exception would be
            # telemetry changing behaviour.
            with contextlib.suppress(Exception):
                current.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                current.record_exception(exc)
            raise


def set_attributes(target: trace.Span, attributes: Mapping[str, Any]) -> None:
    """Attach attributes to a span, skipping ``None`` and never raising.

    Args:
        target: The span to annotate.
        attributes: Names to values. Values that OTel cannot represent are
            rendered with ``str`` rather than dropped, because a missing
            attribute is harder to debug than an ugly one.
    """
    for key, value in attributes.items():
        if value is None:
            continue
        try:
            if isinstance(value, (str, bool, int, float)):
                target.set_attribute(key, value)
            elif isinstance(value, Mapping):
                for sub_key, sub_value in value.items():
                    if sub_value is not None:
                        target.set_attribute(f"{key}.{sub_key}", sub_value)
            elif isinstance(value, (list, tuple)):
                target.set_attribute(key, [str(item) for item in value])
            else:
                target.set_attribute(key, str(value))
        except Exception:  # pragma: no cover - defensive
            logger.debug("could not set span attribute %s", key, exc_info=True)


def add_event(name: str, **attributes: Any) -> None:
    """Add an event to whatever span is current, if any.

    Used for the intent and outcome records, so a turn can be replayed from the
    trace alone without joining against the log export.

    Args:
        name: Event name, e.g. ``tool.intent``.
        **attributes: Content-free attributes, same rules as :func:`span`.
    """
    current = trace.get_current_span()
    if not current.is_recording():
        return
    cleaned = {
        key: value
        for key, value in attributes.items()
        if value is not None and isinstance(value, (str, bool, int, float))
    }
    with contextlib.suppress(Exception):
        current.add_event(name, attributes=cleaned)


def carrier() -> otel_context.Context:
    """Capture the current context so background work can re-enter this trace.

    Call it on the request path, hold the result, and pass it as ``context`` to
    :func:`span` once the work is running somewhere else. Capturing at submit
    time rather than at run time is the whole point: by the time the background
    worker picks the item up, the request's context is long gone.

    Returns:
        The active context, detached from the current task.
    """
    return otel_context.get_current()


__all__ = ["TRACER_NAME", "add_event", "carrier", "set_attributes", "span"]
