"""The log renderer: field names, trace correlation, and the ``extra`` contract.

Three things are pinned here, and only three, because the rest of structlog is
structlog's to test.

**The Cloud Logging field names.** ``severity`` and ``message`` and the two
``logging.googleapis.com/`` keys are not cosmetic: they are the difference
between a log entry that is clickable from a trace and one that merely contains
a hex string. They are also exactly the kind of thing a tidy-up renames.

**That ``extra={...}`` survives to the JSON.** Half the codebase logs structure
that way -- ``extra={"tool": ..., "categories": ...}`` in the redaction plugin,
the whole intent/outcome record set -- and it only works because
``ExtraAdder`` is in the ``foreign_pre_chain``. Drop that one processor and
every one of those fields silently disappears while the log line still looks
fine.

**That configuring twice does not log twice.** Duplicate handlers are the
classic logging bug and they are invisible until someone is reading a log.

The tests restore the root logger afterwards, because a test that reconfigures
global logging and leaves it that way breaks ``caplog`` for everything that runs
after it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from io import StringIO

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from app.observability import logging as observability_logging
from app.observability.logging import (
    CLOUD_SAMPLED_KEY,
    CLOUD_SPAN_KEY,
    CLOUD_TRACE_KEY,
    configure_logging,
)


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """Put the root logger back exactly as it was."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    yield
    root.handlers = handlers
    root.setLevel(level)
    observability_logging._configured = False


def _capture(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    """Configure JSON logging into a buffer and return it."""
    monkeypatch.setenv("CNAV_LOG_FORMAT", "json")
    configure_logging(force=True)
    stream = StringIO()
    handler = logging.getLogger().handlers[0]
    handler.setStream(stream)  # type: ignore[attr-defined]
    return stream


def _lines(stream: StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def test_a_log_line_is_one_json_object(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = _capture(monkeypatch)
    logging.getLogger("app.test").info("hello")

    (entry,) = _lines(stream)
    assert entry["message"] == "hello"


def test_the_level_is_reported_as_cloud_logging_severity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _capture(monkeypatch)
    logging.getLogger("app.test").warning("careful")

    (entry,) = _lines(stream)
    assert entry["severity"] == "WARNING"
    assert "level" not in entry


def test_extra_fields_become_real_json_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The house style for structure. Without ExtraAdder this silently stops."""
    stream = _capture(monkeypatch)
    logging.getLogger("app.test").warning(
        "redacted identifiers out of a tool call",
        extra={"tool": "record_household_profile", "categories": {"email": 1}},
    )

    (entry,) = _lines(stream)
    assert entry["tool"] == "record_household_profile"
    assert entry["categories"] == {"email": 1}


def test_the_logger_name_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = _capture(monkeypatch)
    logging.getLogger("app.tools.submission").info("queued")

    (entry,) = _lines(stream)
    assert entry["logger"] == "app.tools.submission"


def test_an_exception_is_rendered_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _capture(monkeypatch)
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("app.test").exception("failed")

    (entry,) = _lines(stream)
    assert entry["severity"] == "ERROR"
    assert "ValueError: boom" in entry["exception"]


def test_the_trace_is_attached_when_a_span_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This is what makes a log line clickable from the trace view."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    stream = _capture(monkeypatch)

    tracer = TracerProvider().get_tracer(__name__)
    with tracer.start_as_current_span("unit") as active:
        logging.getLogger("app.test").info("inside")
        context = active.get_span_context()

    (entry,) = _lines(stream)
    assert entry[CLOUD_TRACE_KEY] == (
        f"projects/test-project/traces/{context.trace_id:032x}"
    )
    assert entry[CLOUD_SPAN_KEY] == f"{context.span_id:016x}"
    assert entry[CLOUD_SAMPLED_KEY] is True


def test_the_trace_fields_are_absent_rather_than_null_without_a_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An absent field does not match a filter. A null one does."""
    stream = _capture(monkeypatch)
    assert not trace.get_current_span().get_span_context().is_valid

    logging.getLogger("app.test").info("no span here")

    (entry,) = _lines(stream)
    assert CLOUD_TRACE_KEY not in entry
    assert CLOUD_SPAN_KEY not in entry


def test_the_trace_id_stands_alone_when_the_project_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locally there is no project. Half a resource name would be worse."""
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    stream = _capture(monkeypatch)

    tracer = TracerProvider().get_tracer(__name__)
    with tracer.start_as_current_span("unit") as active:
        logging.getLogger("app.test").info("inside")
        expected = f"{active.get_span_context().trace_id:032x}"

    (entry,) = _lines(stream)
    assert entry[CLOUD_TRACE_KEY] == expected


def test_configuring_twice_does_not_double_every_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _capture(monkeypatch)
    configure_logging()  # not forced: should be a no-op
    logging.getLogger().handlers[0].setStream(stream)  # type: ignore[attr-defined]

    logging.getLogger("app.test").info("once")

    assert len(_lines(stream)) == 1


def test_the_console_renderer_is_used_when_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Colourless JSON in a terminal is a worse experience, not a purer one."""
    monkeypatch.setenv("CNAV_LOG_FORMAT", "console")
    configure_logging(force=True)
    stream = StringIO()
    logging.getLogger().handlers[0].setStream(stream)  # type: ignore[attr-defined]

    logging.getLogger("app.test").info("readable")

    rendered = stream.getvalue()
    assert "readable" in rendered
    with pytest.raises(json.JSONDecodeError):
        json.loads(rendered)


def test_uvicorns_own_handlers_are_folded_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uvicorn configures itself, so its lines would bypass the root handler."""
    uvicorn_logger = logging.getLogger("uvicorn.access")
    uvicorn_logger.addHandler(logging.StreamHandler())
    uvicorn_logger.propagate = False

    _capture(monkeypatch)

    assert uvicorn_logger.handlers == []
    assert uvicorn_logger.propagate is True


def test_the_log_level_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    stream = _capture(monkeypatch)

    logging.getLogger("app.test").info("dropped")
    logging.getLogger("app.test").warning("kept")

    assert [entry["message"] for entry in _lines(stream)] == ["kept"]
