"""The last thing between the transcript and the bucket.

If this module is wrong, the failure is not a missing metric -- it is the full
text of somebody's conversation about their immigration status and their
hospital bill sitting in GCS with a BigQuery table over it. So the tests are
written as a set of claims about what can reach the delegate, and the delegate
is a recorder rather than a mock, so each one is an assertion about the actual
payload.

Four things are pinned:

* **Nothing identifying gets through.** Text parts, reasoning parts, tool-call
  arguments and tool-call responses, in inputs, outputs and the system
  instruction.
* **The shape is unchanged.** Same message count, same roles, same part types,
  same ids, same ``finish_reason``. The BigQuery external table and the
  ``completions_view`` are schema-on-read; a hook that returned a tidier
  structure would break every query written against them.
* **The originals are not touched.** The instrumentation is still holding these
  objects to build the span it exports next.
* **A failure drops the upload.** Not "logs and continues", which would upload
  the raw text.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from opentelemetry.util.genai import types
from opentelemetry.util.genai.completion_hook import _NoOpCompletionHook

from app.observability import completion_hook as hook_module
from app.observability.completion_hook import (
    RedactingCompletionHook,
    redacting_upload_hook,
)

SENSITIVE = (
    "My name is Maria Gonzalez, DOB 04/11/1988, reachable at maria.g@example.com "
    "or (559) 555-0134."
)


class _Recorder:
    """A completion hook that keeps what it was handed."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def on_completion(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)

    @property
    def last(self) -> dict[str, Any]:
        assert self.calls, "the delegate was never called"
        return self.calls[-1]


class _Exploding:
    def on_completion(self, **kwargs: Any) -> None:
        raise RuntimeError("the bucket is gone")


def _inputs() -> list[types.InputMessage]:
    return [
        types.InputMessage(role="user", parts=[types.Text(content=SENSITIVE)]),
    ]


def _outputs() -> list[types.OutputMessage]:
    return [
        types.OutputMessage(
            role="assistant",
            parts=[types.Text(content=f"Thank you. {SENSITIVE}")],
            finish_reason="stop",
        )
    ]


def _text(payload: list[Any]) -> str:
    """Every string anywhere in a list of messages."""
    return repr(payload)


def test_the_prompt_is_redacted_before_it_reaches_the_uploader() -> None:
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(inputs=_inputs())

    written = _text(recorder.last["inputs"])
    assert "Maria Gonzalez" not in written
    assert "maria.g@example.com" not in written
    assert "555-0134" not in written
    assert "[redacted:email]" in written


def test_the_reply_is_redacted_too() -> None:
    """The agent repeats back what it was told -- 'so, Maria, for a household of
    four' -- so an output-only leak is just as likely as an input one."""
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(outputs=_outputs())

    assert "Maria Gonzalez" not in _text(recorder.last["outputs"])


def test_the_system_instruction_is_redacted() -> None:
    """It is this repository's own text and should be clean. "Should be" is not
    a control."""
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(
        system_instruction=[types.Text(content=SENSITIVE)]
    )

    assert "Maria Gonzalez" not in _text(recorder.last["system_instruction"])


def test_reasoning_parts_are_redacted() -> None:
    """Thinking text quotes the user more freely than the reply does."""
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(
        outputs=[
            types.OutputMessage(
                role="assistant",
                parts=[types.Reasoning(content=f"The user said: {SENSITIVE}")],
                finish_reason="stop",
            )
        ]
    )

    assert "Maria Gonzalez" not in _text(recorder.last["outputs"])


def test_tool_call_arguments_are_redacted() -> None:
    """``PiiArgumentPlugin`` already cleans arguments for tools this agent
    declares. This is the backstop for the rest, and for nested values."""
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(
        outputs=[
            types.OutputMessage(
                role="assistant",
                parts=[
                    types.ToolCall(
                        name="record_household_profile",
                        id="call-1",
                        arguments={
                            "county": "Fresno",
                            "contact": {"email": "maria.g@example.com"},
                        },
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )

    (message,) = recorder.last["outputs"]
    (call,) = message.parts
    assert call.arguments["contact"]["email"] == "[redacted:email]"
    assert call.arguments["county"] == "Fresno"
    assert call.name == "record_household_profile"
    assert call.id == "call-1"


def test_tool_responses_are_redacted() -> None:
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(
        inputs=[
            types.InputMessage(
                role="tool",
                parts=[
                    types.ToolCallResponse(
                        id="call-1",
                        response={"status": "success", "data": {"summary": SENSITIVE}},
                    )
                ],
            )
        ]
    )

    (message,) = recorder.last["inputs"]
    (response,) = message.parts
    assert "Maria Gonzalez" not in str(response.response)
    assert response.response["status"] == "success"
    assert response.id == "call-1"


def test_the_structure_the_bigquery_table_reads_is_unchanged() -> None:
    """Same messages, same roles, same part types, same finish reason. The
    external table and ``completions_view`` are schema-on-read."""
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(
        inputs=_inputs(), outputs=_outputs()
    )

    (sent_in,) = recorder.last["inputs"]
    (sent_out,) = recorder.last["outputs"]
    assert sent_in.role == "user"
    assert isinstance(sent_in.parts[0], types.Text)
    assert sent_out.role == "assistant"
    assert sent_out.finish_reason == "stop"
    assert isinstance(sent_out.parts[0], types.Text)


def test_the_instrumentations_own_objects_are_left_alone() -> None:
    """These are still being used to build the span that gets exported next.
    Redacting in place would mean this hook silently edits the trace as well."""
    original = _inputs()
    RedactingCompletionHook(_Recorder()).on_completion(inputs=original)

    assert original[0].parts[0].content == SENSITIVE


def test_tool_definitions_pass_straight_through() -> None:
    """This repository's own schemas, identical on every call, and the uploader
    hashes them to deduplicate."""
    definitions = [
        types.FunctionToolDefinition(
            name="search_benefit_program_corpus",
            description="Search the corpus",
            parameters={"question": "string"},
        )
    ]
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion(tool_definitions=definitions)

    assert recorder.last["tool_definitions"] is definitions


def test_the_span_and_log_record_are_forwarded_untouched() -> None:
    """The uploader correlates the uploaded blob back to the span by writing a
    ref onto it. Dropping these kwargs would orphan every upload."""
    recorder = _Recorder()
    sentinel = object()
    RedactingCompletionHook(recorder).on_completion(
        inputs=_inputs(), span=sentinel, log_record=None
    )

    assert recorder.last["span"] is sentinel
    assert recorder.last["log_record"] is None


def test_an_empty_completion_is_forwarded_not_dropped() -> None:
    recorder = _Recorder()
    RedactingCompletionHook(recorder).on_completion()

    assert recorder.last["inputs"] == []
    assert recorder.last["outputs"] == []


def test_a_redaction_failure_drops_the_upload(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Losing one observability record is recoverable. Writing an unredacted
    transcript to a bucket is not."""

    def explode(_value: Any) -> Any:
        raise RuntimeError("unexpected shape")

    monkeypatch.setattr(hook_module, "redact_tree", explode)
    recorder = _Recorder()

    with caplog.at_level(logging.ERROR):
        RedactingCompletionHook(recorder).on_completion(inputs=_inputs())

    assert recorder.calls == []
    assert "dropping the upload" in caplog.text


def test_a_part_that_cannot_be_copied_drops_the_upload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If a future release stops making these dataclasses, the wrong failure is
    an unredacted upload."""

    class NotADataclass:
        content = SENSITIVE

    recorder = _Recorder()
    with caplog.at_level(logging.ERROR):
        RedactingCompletionHook(recorder).on_completion(
            system_instruction=[NotADataclass()]
        )

    assert recorder.calls == []


def test_an_upload_failure_does_not_reach_the_model_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This runs on the model's completion path. A raise here is a failed turn."""
    with caplog.at_level(logging.ERROR):
        RedactingCompletionHook(_Exploding()).on_completion(inputs=_inputs())

    assert "completion upload failed" in caplog.text


def test_the_redaction_is_reported_as_counts_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The log line about a leak must not itself contain the leak."""
    with caplog.at_level(logging.INFO):
        RedactingCompletionHook(_Recorder()).on_completion(inputs=_inputs())

    (record,) = [
        r for r in caplog.records if getattr(r, "record", "") == "completion_redaction"
    ]
    assert set(record.categories) == {"name", "dob", "email", "phone"}
    assert "Maria" not in caplog.text


def test_a_clean_completion_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """Most turns are clean. A per-call INFO line would drown the ones that are
    not."""
    with caplog.at_level(logging.INFO):
        RedactingCompletionHook(_Recorder()).on_completion(
            inputs=[
                types.InputMessage(
                    role="user", parts=[types.Text(content="How does Medi-Cal work?")]
                )
            ]
        )

    assert not [
        r for r in caplog.records if getattr(r, "record", "") == "completion_redaction"
    ]


# --- The entry-point factory ---------------------------------------------------


def test_the_factory_wraps_the_real_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK=redacting-upload`` resolves
    to this function, and what it returns is what sees every transcript."""
    delegate = _Recorder()
    monkeypatch.setattr(
        "opentelemetry.util.genai._upload.upload_completion_hook", lambda: delegate
    )

    built = redacting_upload_hook()

    assert isinstance(built, RedactingCompletionHook)
    assert built._delegate is delegate


def test_the_factory_does_not_wrap_a_no_op(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Uploads are unconfigured locally. A redactor reporting work it did on
    data nobody stored is a worse signal than a warning saying so."""
    monkeypatch.setattr(
        "opentelemetry.util.genai._upload.upload_completion_hook",
        _NoOpCompletionHook,
    )

    with caplog.at_level(logging.WARNING):
        built = redacting_upload_hook()

    assert isinstance(built, _NoOpCompletionHook)
    assert "not configured" in caplog.text


def test_the_factory_never_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """It is called during instrumentation setup. A hook that fails to load
    takes the process with it."""

    def explode() -> Any:
        raise RuntimeError("no fsspec")

    monkeypatch.setattr(
        "opentelemetry.util.genai._upload.upload_completion_hook", explode
    )

    with caplog.at_level(logging.ERROR):
        built = redacting_upload_hook()

    assert isinstance(built, _NoOpCompletionHook)


def test_the_entry_point_is_declared_and_resolvable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hook is loaded by name from an entry point group, inside
    instrumentation this code never calls. An import is not enough -- without
    the ``pyproject.toml`` declaration the name the Terraform sets resolves to
    nothing, the loader falls back to a no-op, and prompt logging stops
    entirely, which looks exactly like nothing being wrong.

    The delegate is patched out because the real one would try to configure an
    fsspec upload; what is under test is that the *name* resolves to this
    module's factory.
    """
    from opentelemetry.util.genai.completion_hook import load_completion_hook

    delegate = _Recorder()
    monkeypatch.setattr(
        "opentelemetry.util.genai._upload.upload_completion_hook", lambda: delegate
    )
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK", "redacting-upload")

    loaded = load_completion_hook()

    assert isinstance(loaded, RedactingCompletionHook)
