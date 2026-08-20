"""The intent/outcome records: what they contain, and what they must not.

The value of these records is that two of them can be joined and compared, so
what is pinned here is the join and the pairing -- an intent with no outcome, or
an outcome carrying a different ``invocation_id``, is a record set nobody can
query.

The second half is negative and matters more. This plugin writes tool arguments
into a log line that ends up in BigQuery, which means it is one careless field
away from being the leak that ``PiiArgumentPlugin`` exists to prevent. So:
result *summaries* rather than results, and a test that a value buried in a
tool's returned data does not appear in the record. The plugin's protection
against leaking arguments is its position in the plugin list, which
``tests/integration/test_agent.py`` asserts; what is checked here is that it
does not invent a second path of its own.

Everything runs through ``caplog`` on the real ``logging`` module rather than a
mock, because the ``extra={...}`` contract with
``app/observability/logging.py`` is exactly the thing that breaks silently.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from google.adk.agents import LlmAgent
from google.adk.events import EventActions
from google.adk.models import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.observability.intent_outcome import (
    IntentOutcomePlugin,
    _part_kinds,
    _summarise,
    _verdict,
)
from app.privacy.pseudonym import SALT_ENV, pseudonymise, reset_salt_cache
from app.schemas.common import ErrorCode, fail


class _Tool(BaseTool):
    """A tool that exists only to have a name."""

    def __init__(self, name: str = "record_household_profile") -> None:
        super().__init__(name=name, description="test tool")


def _records(caplog: pytest.LogCaptureFixture, kind: str) -> list[logging.LogRecord]:
    """Every captured record of one kind, in order."""
    return [r for r in caplog.records if getattr(r, "record", None) == kind]


def _one(caplog: pytest.LogCaptureFixture, kind: str) -> logging.LogRecord:
    records = _records(caplog, kind)
    assert len(records) == 1, f"expected one {kind}, got {len(records)}"
    return records[0]


@pytest.mark.asyncio
async def test_a_tool_call_writes_an_intent_and_an_outcome(
    tool_context: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    plugin = IntentOutcomePlugin()
    tool = _Tool()
    args = {"county": "Fresno", "household_size": 4}

    with caplog.at_level(logging.INFO):
        await plugin.before_tool_callback(
            tool=tool, tool_args=args, tool_context=tool_context
        )
        await plugin.after_tool_callback(
            tool=tool,
            tool_args=args,
            tool_context=tool_context,
            result={"status": "success", "data": {"profile_id": "p1"}},
        )

    intent = _one(caplog, "tool_intent")
    outcome = _one(caplog, "tool_outcome")
    assert intent.tool == outcome.tool == "record_household_profile"
    assert intent.invocation_id == outcome.invocation_id == "test-invocation"
    assert intent.arguments == args
    assert intent.argument_names == ["county", "household_size"]


@pytest.mark.asyncio
async def test_the_outcome_carries_the_status_and_the_error_code(
    tool_context: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    plugin = IntentOutcomePlugin()
    tool = _Tool("submit_benefit_application_package")

    with caplog.at_level(logging.INFO):
        await plugin.after_tool_callback(
            tool=tool,
            tool_args={},
            tool_context=tool_context,
            result=fail(ErrorCode.CONFIRMATION_REQUIRED, "ask first", "wait"),
        )

    outcome = _one(caplog, "tool_outcome")
    assert outcome.status == "error"
    assert outcome.error_code == "CONFIRMATION_REQUIRED"


@pytest.mark.asyncio
async def test_latency_is_measured_only_when_the_start_was_seen(
    tool_context: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    """An outcome with no matching intent reports no latency, not a fake zero."""
    plugin = IntentOutcomePlugin()
    tool = _Tool()

    with caplog.at_level(logging.INFO):
        await plugin.after_tool_callback(
            tool=tool, tool_args={}, tool_context=tool_context, result={}
        )
    assert _one(caplog, "tool_outcome").latency_ms is None

    caplog.clear()
    with caplog.at_level(logging.INFO):
        await plugin.before_tool_callback(
            tool=tool, tool_args={}, tool_context=tool_context
        )
        await plugin.after_tool_callback(
            tool=tool, tool_args={}, tool_context=tool_context, result={}
        )
    assert _one(caplog, "tool_outcome").latency_ms >= 0


@pytest.mark.asyncio
async def test_the_result_is_summarised_and_never_reproduced(
    tool_context: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    """This record lands in BigQuery. The case data must not ride along."""
    plugin = IntentOutcomePlugin()

    with caplog.at_level(logging.INFO):
        await plugin.after_tool_callback(
            tool=_Tool("assess_federal_poverty_level"),
            tool_args={},
            tool_context=tool_context,
            result={
                "status": "success",
                "data": {"monthly_income": 4211.55, "fpl_percentage": 138.2},
                "notes": ["2026 guidelines"],
                "citations": ["Federal Register 2026"],
            },
        )

    outcome = _one(caplog, "tool_outcome")
    assert outcome.result_summary == {
        "data_keys": ["fpl_percentage", "monthly_income"],
        "note_count": 1,
        "citation_count": 1,
    }
    assert "4211.55" not in str(outcome.result_summary)


@pytest.mark.asyncio
async def test_a_transfer_is_recorded_as_a_delegation(
    tool_context: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    """The one place the model actually states what it is trying to do."""
    plugin = IntentOutcomePlugin()

    with caplog.at_level(logging.INFO):
        await plugin.before_tool_callback(
            tool=_Tool("transfer_to_agent"),
            tool_args={"agent_name": "eligibility_screener_agent"},
            tool_context=tool_context,
        )

    delegation = _one(caplog, "delegation")
    assert delegation.from_agent == "test_agent"
    assert delegation.to_agent == "eligibility_screener_agent"
    assert not _records(caplog, "tool_intent")


@pytest.mark.asyncio
async def test_two_calls_to_one_tool_keep_their_own_latencies(
    tool_context: ToolContext, caplog: pytest.LogCaptureFixture
) -> None:
    """A turn can search the corpus twice. Keyed on invocation and tool name
    alone, the second outcome would consume the first call's start time and the
    first would report nothing -- so the key carries ``function_call_id``."""
    plugin = IntentOutcomePlugin()
    tool = _Tool("search_benefit_program_corpus")
    second = ToolContext(
        tool_context._invocation_context,
        event_actions=EventActions(),
        function_call_id="second-function-call-id",
    )

    with caplog.at_level(logging.INFO):
        for context, question in ((tool_context, "a"), (second, "b")):
            await plugin.before_tool_callback(
                tool=tool, tool_args={"question": question}, tool_context=context
            )
        for context in (tool_context, second):
            await plugin.after_tool_callback(
                tool=tool, tool_args={}, tool_context=context, result={}
            )

    latencies = [record.latency_ms for record in _records(caplog, "tool_outcome")]
    assert len(latencies) == 2
    assert all(latency is not None for latency in latencies)


@pytest.mark.asyncio
async def test_the_bookkeeping_is_bounded(tool_context: ToolContext) -> None:
    """A dict that is only ever written to is a leak in a long-lived process."""
    plugin = IntentOutcomePlugin(max_tracked=3)
    for index in range(10):
        await plugin.before_tool_callback(
            tool=_Tool(f"tool_{index}"), tool_args={}, tool_context=tool_context
        )
    assert len(plugin._started) == 3


@pytest.mark.asyncio
async def test_a_model_call_writes_an_intent_and_an_outcome(
    caplog: pytest.LogCaptureFixture,
) -> None:
    plugin = IntentOutcomePlugin()
    context = _CallbackContext()
    request = _Request(model="gemini-3.6-flash", contents=[1, 2, 3])

    with caplog.at_level(logging.INFO):
        await plugin.before_model_callback(
            callback_context=context, llm_request=request
        )
        await plugin.after_model_callback(
            callback_context=context,
            llm_response=LlmResponse(
                content=types.Content(
                    role="model", parts=[types.Part(text="Hello there")]
                ),
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=120,
                    candidates_token_count=40,
                    total_token_count=160,
                ),
            ),
        )

    intent = _one(caplog, "model_intent")
    outcome = _one(caplog, "model_outcome")
    assert intent.model == "gemini-3.6-flash"
    assert intent.message_count == 3
    assert intent.tool_count == 2
    assert outcome.part_kinds == ["text"]
    assert outcome.total_tokens == 160
    assert outcome.latency_ms is not None


@pytest.mark.asyncio
async def test_a_streaming_chunk_is_not_a_model_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Timing a partial response reports the latency of a token."""
    plugin = IntentOutcomePlugin()

    with caplog.at_level(logging.INFO):
        await plugin.after_model_callback(
            callback_context=_CallbackContext(),
            llm_response=LlmResponse(partial=True),
        )

    assert not _records(caplog, "model_outcome")


@pytest.mark.asyncio
async def test_the_model_record_counts_parts_and_never_quotes_them(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Token counts and part kinds are the diagnostic; the text is the
    conversation."""
    plugin = IntentOutcomePlugin()
    reply = "you may qualify for Medi-Cal"

    with caplog.at_level(logging.INFO):
        await plugin.after_model_callback(
            callback_context=_CallbackContext(),
            llm_response=LlmResponse(
                content=types.Content(role="model", parts=[types.Part(text=reply)])
            ),
        )

    outcome = _one(caplog, "model_outcome")
    assert reply not in str(outcome.__dict__)


@pytest.mark.asyncio
async def test_a_contentless_response_is_visible_as_such(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The malformed-function-call turn. Invisible in a latency chart, which is
    why MAX_MODEL_RETRIES had to be found by reading transcripts."""
    plugin = IntentOutcomePlugin()

    with caplog.at_level(logging.INFO):
        await plugin.after_model_callback(
            callback_context=_CallbackContext(),
            llm_response=LlmResponse(content=types.Content(role="model", parts=[])),
        )

    assert _one(caplog, "model_outcome").part_kinds == []


@pytest.mark.asyncio
async def test_every_callback_returns_none(
    tool_context: ToolContext,
) -> None:
    """An observer that returns a value is not an observer. ADK stops at the
    first plugin that returns something, so a stray return here would suppress
    the tool call it is describing."""
    plugin = IntentOutcomePlugin()
    tool = _Tool()
    context = _CallbackContext()

    assert (
        await plugin.before_tool_callback(
            tool=tool, tool_args={}, tool_context=tool_context
        )
        is None
    )
    assert (
        await plugin.after_tool_callback(
            tool=tool, tool_args={}, tool_context=tool_context, result={}
        )
        is None
    )
    assert (
        await plugin.before_model_callback(
            callback_context=context, llm_request=_Request()
        )
        is None
    )
    assert (
        await plugin.after_model_callback(
            callback_context=context, llm_response=LlmResponse()
        )
        is None
    )
    assert (
        await plugin.after_agent_callback(
            agent=LlmAgent(name="a", model="gemini-3.6-flash"),
            callback_context=context,
        )
        is None
    )


@pytest.mark.asyncio
async def test_the_person_is_a_pseudonym_not_an_identifier(
    tool_context: ToolContext,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every record needs a grouping key -- "how many turns did one screening
    take" is unanswerable without one. The id the calling application supplies
    is very likely a county case number or an email address, so what goes in the
    field is an HMAC of it."""
    monkeypatch.setenv(SALT_ENV, "test-salt")
    reset_salt_cache()
    plugin = IntentOutcomePlugin()

    with caplog.at_level(logging.INFO):
        await plugin.before_tool_callback(
            tool=_Tool(), tool_args={}, tool_context=tool_context
        )

    intent = _one(caplog, "tool_intent")
    assert intent.user == pseudonymise("test-user")
    assert intent.user is not None
    assert "test-user" not in intent.user
    reset_salt_cache()


@pytest.mark.asyncio
async def test_nothing_is_written_to_session_state(
    tool_context: ToolContext,
) -> None:
    """A state write in a callback emits a content-less event, which
    ``agents-cli eval run`` rejects -- so an observability plugin written the
    obvious way takes down the whole eval suite."""
    plugin = IntentOutcomePlugin()
    before = dict(tool_context.state.to_dict())

    await plugin.before_tool_callback(
        tool=_Tool(), tool_args={"county": "Fresno"}, tool_context=tool_context
    )
    await plugin.after_tool_callback(
        tool=_Tool(), tool_args={}, tool_context=tool_context, result={}
    )

    assert tool_context.state.to_dict() == before


# --- The reducers, on their own ------------------------------------------------


def test_an_unrecognised_result_is_unknown_rather_than_success() -> None:
    """ADK delivers results from tools this repository did not write."""
    assert _verdict({"anything": 1}) == ("unknown", None)
    assert _verdict("a string") == ("unknown", None)
    assert _verdict({"status": "success"}) == ("success", None)


def test_an_error_with_no_code_is_still_reported_as_an_error() -> None:
    assert _verdict({"status": "error"}) == ("error", "UNSPECIFIED")


def test_the_summary_of_a_non_dict_is_its_type() -> None:
    assert _summarise([1, 2, 3]) == {"type": "list"}


def test_part_kinds_distinguishes_calls_from_text() -> None:
    response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(text="one moment"),
                types.Part(
                    function_call=types.FunctionCall(name="transfer_to_agent", args={})
                ),
            ],
        )
    )
    assert _part_kinds(response) == ["text", "function_call"]


class _CallbackContext:
    """The two attributes the plugin reads off a CallbackContext."""

    invocation_id = "test-invocation"
    agent_name = "coverage_navigator_coordinator"


class _Request:
    """An LlmRequest stand-in. Only counted, never inspected."""

    def __init__(self, model: str = "gemini-3.6-flash", contents: Any = None) -> None:
        self.model = model
        self.contents = contents or []
        self.tools_dict = {
            "search_benefit_program_corpus": object(),
            "exit_loop": object(),
        }
