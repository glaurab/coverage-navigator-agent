"""One JSON object per log line, with the trace already attached.

Cloud Logging will happily accept plain text. What it will not do with plain
text is let you filter on it, and the queries that matter here are structural
ones -- every redaction event in the last hour, every tool outcome with a
non-null ``error_code``, every turn where the judge rewrote a reply. Those are
field lookups on a JSON payload or they are grep.

**structlog renders, the standard library still writes.** Every module in this
agent already calls ``logging.getLogger(__name__)``, and rewriting all of them
to a second logging API would be a large diff whose only effect is a different
import. Instead ``ProcessorFormatter`` is installed on the root handler with a
``foreign_pre_chain``, which puts stdlib records through the same processors as
structlog ones. A line written as::

    logger.warning("redacted identifiers out of a tool call",
                   extra={"tool": tool.name, "categories": counts})

comes out as a JSON object with ``tool`` and ``categories`` as real fields.
That is what ``ExtraAdder`` is doing in the chain, and it is why ``extra=`` is
the house style for structure rather than f-strings.

**Cloud Logging's names, not OTel's.** ``severity`` rather than ``level``,
``message`` rather than ``event``, and the trace under the two
``logging.googleapis.com/`` keys the log agent looks for. Getting those names
right is the difference between a log entry that is *correlated* with a trace --
clickable, filterable, shown inline in the trace view -- and one that merely
contains a hex string.

**The trace comes from the active span, at render time.** Not from a context
variable somebody has to remember to set. If there is no span, the keys are
absent rather than null, because an absent field does not match a filter and a
null one does.

**Console locally, JSON when deployed.** A developer reading colourless JSON in
a terminal is worse off than one reading a formatted line, and nothing in the
container is reading colour. ``CNAV_LOG_FORMAT`` forces either.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Final

import structlog
from opentelemetry import trace

CLOUD_TRACE_KEY: Final = "logging.googleapis.com/trace"
CLOUD_SPAN_KEY: Final = "logging.googleapis.com/spanId"
CLOUD_SAMPLED_KEY: Final = "logging.googleapis.com/trace_sampled"

_SEVERITY: Final = {
    "debug": "DEBUG",
    "info": "INFO",
    "warning": "WARNING",
    "warn": "WARNING",
    "error": "ERROR",
    "critical": "CRITICAL",
    "exception": "ERROR",
}

_NOISY_LOGGERS: Final = ("uvicorn", "uvicorn.error", "uvicorn.access")
"""Loggers that install handlers of their own.

Uvicorn configures itself on startup, so its lines would bypass the root
handler and come out as plain text next to everything else's JSON. Clearing the
handlers and letting them propagate is the documented way to fold them in."""

_configured = False


def add_severity(
    _logger: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Rename the level to Cloud Logging's ``severity``.

    Args:
        _logger: Unused; part of the processor signature.
        method_name: The logging method that was called.
        event_dict: The record being built, mutated and returned.

    Returns:
        The record with a ``severity`` field.
    """
    level = event_dict.pop("level", None) or method_name
    event_dict["severity"] = _SEVERITY.get(str(level).lower(), "DEFAULT")
    return event_dict


def add_trace_context(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Attach the active trace and span, in the form the log agent expects.

    The trace is written as a full resource name, which is what makes the entry
    joinable to the trace: a bare hex id is not enough, Cloud Logging needs the
    project. ``GOOGLE_CLOUD_PROJECT`` is read on every call rather than cached,
    because tests set it after import and a cached empty string would be
    permanent.

    Args:
        _logger: Unused; part of the processor signature.
        _method_name: Unused; part of the processor signature.
        event_dict: The record being built, mutated and returned.

    Returns:
        The record, with trace fields added when a span is active and untouched
        when one is not.
    """
    context = trace.get_current_span().get_span_context()
    if not context.is_valid:
        return event_dict

    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    trace_id = format(context.trace_id, "032x")
    event_dict[CLOUD_TRACE_KEY] = (
        f"projects/{project}/traces/{trace_id}" if project else trace_id
    )
    event_dict[CLOUD_SPAN_KEY] = format(context.span_id, "016x")
    event_dict[CLOUD_SAMPLED_KEY] = bool(context.trace_flags.sampled)
    return event_dict


def _use_json() -> bool:
    """Whether to render JSON, honouring ``CNAV_LOG_FORMAT`` first."""
    configured = os.environ.get("CNAV_LOG_FORMAT", "").strip().lower()
    if configured in ("json", "console"):
        return configured == "json"
    # No TTY means nothing is reading this by eye: a container, a CI job, or a
    # process whose output is being piped somewhere that wants fields.
    return not sys.stderr.isatty()


def configure_logging(level: int | str | None = None, *, force: bool = False) -> None:
    """Install the JSON (or console) renderer on the root logger.

    Called from ``app/fast_api_app.py`` and nowhere else. Deliberately not from
    ``app/agent.py``: importing the agent happens in tests too, and this
    replaces the root handler, which would take ``caplog`` with it. The server
    is the process that needs structured output; a test run is a person at a
    terminal.

    Safe to call more than once: the second call is a no-op unless ``force`` is
    set, so an import cycle or a second entry point cannot end up with two
    handlers writing every line twice.

    Args:
        level: Root log level. Defaults to ``LOG_LEVEL`` from the environment,
            then INFO.
        force: Reconfigure even if this has already run. For tests.
    """
    global _configured
    if _configured and not force:
        return

    resolved = level if level is not None else os.environ.get("LOG_LEVEL", "INFO")

    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        add_severity,
        add_trace_context,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if _use_json():
        # ``event`` is structlog's name for the message; Cloud Logging shows
        # ``message`` as the summary line, so an entry keyed ``event`` renders
        # as an empty row in the console with the text hidden in the payload.
        renderer: Any = structlog.processors.JSONRenderer()
        shared.append(structlog.processors.EventRenamer("message"))
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=[
            *shared,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=renderer,
        # Records from ``logging`` rather than structlog -- which is nearly all
        # of them here -- go through the same chain, with ExtraAdder pulling
        # ``extra={...}`` up into the event dict as real fields.
        foreign_pre_chain=[structlog.stdlib.ExtraAdder(), *shared],
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(resolved)

    for name in _NOISY_LOGGERS:
        noisy = logging.getLogger(name)
        noisy.handlers = []
        noisy.propagate = True

    _configured = True


__all__ = [
    "CLOUD_SAMPLED_KEY",
    "CLOUD_SPAN_KEY",
    "CLOUD_TRACE_KEY",
    "add_severity",
    "add_trace_context",
    "configure_logging",
]
