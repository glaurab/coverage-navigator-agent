# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The retry that covers a model turn with nothing in it.

The plugin is a subclass of ADK's ``ReflectAndRetryModelPlugin``, so two kinds
of test live here: what it does with each shape of response, and whether the
one private method it overrides still exists upstream. The second kind matters
more than it looks -- an ADK release that renames ``_check_for_model_error``
would leave a plugin that inherits everything, overrides nothing, and quietly
stops retrying.
"""

from __future__ import annotations

import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import ReflectAndRetryModelPlugin
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types

from app.reliability.silence import (
    NO_CONTENT_ERROR_CODE,
    ReflectAndRetryOnSilencePlugin,
)


def context(invocation_id: str = "inv-1") -> CallbackContext:
    return CallbackContext(
        InvocationContext(
            session_service=InMemorySessionService(),
            invocation_id=invocation_id,
            agent=LlmAgent(name="test_agent", model="gemini-3.6-flash"),
            session=Session(
                id="test-session",
                app_name="coverage-navigator-agent",
                user_id="test-user",
            ),
        )
    )


def spoken(
    text: str = "Here is what I found.", *, partial: bool = False
) -> LlmResponse:
    return LlmResponse(
        content=types.ModelContent(parts=[types.Part.from_text(text=text)]),
        partial=partial,
        finish_reason=types.FinishReason.STOP,
    )


def silent(*, partial: bool = False) -> LlmResponse:
    """What the model returns when it succeeds and says nothing at all."""
    return LlmResponse(partial=partial, finish_reason=types.FinishReason.STOP)


def malformed(*, partial: bool = False, text: str | None = None) -> LlmResponse:
    """What ADK makes of a function call the model got wrong."""
    return LlmResponse(
        content=(
            types.ModelContent(parts=[types.Part.from_text(text=text)])
            if text
            else None
        ),
        partial=partial,
        error_code="MALFORMED_FUNCTION_CALL",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )


def retry_calls(response: LlmResponse | None) -> list[str]:
    if response is None or not response.content or not response.content.parts:
        return []
    return [
        part.function_call.name
        for part in response.content.parts
        if part.function_call and part.function_call.name
    ]


async def run(plugin: ReflectAndRetryOnSilencePlugin, *responses: LlmResponse):
    """One model call: the before hook, then each response it produced."""
    ctx = context()
    await plugin.before_model_callback(callback_context=ctx, llm_request=LlmRequest())
    return [
        await plugin.after_model_callback(callback_context=ctx, llm_response=r)
        for r in responses
    ]


@pytest.mark.asyncio
async def test_a_turn_that_produced_nothing_is_sent_back_to_the_model() -> None:
    """The whole point: silence is retried instead of shown to the person.

    A response with ``finish_reason: STOP`` and no parts is not an error to
    ADK's streaming path -- the event is dropped and the invocation ends. To
    somebody asking about health coverage that is indistinguishable from being
    ignored.
    """
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    [result] = await run(plugin, silent())

    assert retry_calls(result) == ["adk_handle_model_error"]


@pytest.mark.asyncio
async def test_the_silent_response_carries_the_same_code_adk_uses() -> None:
    """ADK names this failure ``MODEL_RETURNED_NO_CONTENT`` when it is not
    streaming. Reusing the string keeps one log query covering both paths."""
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)
    response = silent()

    await run(plugin, response)

    assert response.error_code == NO_CONTENT_ERROR_CODE
    assert response.error_message


@pytest.mark.asyncio
async def test_a_trailing_empty_chunk_after_an_answer_is_not_a_silent_turn() -> None:
    """The expensive false positive, and the reason for the bookkeeping.

    With progressive SSE streaming off -- one environment variable away -- the
    aggregator emits the merged text and *then* a raw finish chunk carrying no
    parts and not marked partial. Retrying on that would re-answer a question
    the person has already read, and show them the answer twice.
    """
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    _, trailing = await run(plugin, spoken(), silent())

    assert retry_calls(trailing) == []


@pytest.mark.asyncio
async def test_a_streamed_chunk_carrying_no_text_is_left_alone() -> None:
    """Partial responses are mid-flight, not outcomes."""
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    [result] = await run(plugin, silent(partial=True))

    assert retry_calls(result) == []


@pytest.mark.asyncio
async def test_a_normal_answer_is_returned_untouched() -> None:
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    [result] = await run(plugin, spoken())

    assert result is None


@pytest.mark.asyncio
async def test_malformed_function_calls_are_still_retried() -> None:
    """The inherited behaviour is the reason for subclassing rather than
    replacing; a regression here would trade one silent failure for another."""
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    [result] = await run(plugin, malformed())

    assert retry_calls(result) == ["adk_handle_model_error"]


@pytest.mark.asyncio
async def test_one_malformed_turn_costs_one_retry_and_not_two() -> None:
    """Progressive SSE reports the failure twice, and it is one failure.

    Every chunk of a streamed call is marked partial, including the one
    carrying `finish_reason: MALFORMED_FUNCTION_CALL`, and the aggregate that
    closes the call carries the same code again. The base plugin counts each
    response it is handed, so passing both through spends a budget of two
    retries on a single malformed turn -- which is what dropped two of
    twenty-two golden cases in one run. Only the aggregate is counted here.
    """
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    chunk, aggregate = await run(plugin, malformed(partial=True), malformed())

    assert retry_calls(chunk) == []
    assert retry_calls(aggregate) == ["adk_handle_model_error"]


@pytest.mark.asyncio
async def test_a_malformed_call_after_streamed_text_is_still_retried() -> None:
    """The "it already spoke" shortcut must not swallow a real error.

    Saying something and then failing is still failing: the shortcut exists for
    the aggregator's empty trailing chunk, which carries no error code at all.
    """
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    _, result = await run(plugin, spoken(partial=True), malformed())

    assert retry_calls(result) == ["adk_handle_model_error"]


@pytest.mark.asyncio
async def test_the_retries_run_out_and_the_turn_ends_as_an_error() -> None:
    """Two retries, then stop. A loop that keeps re-asking a model that keeps
    saying nothing burns the caller's quota instead of the caller's patience;
    the error response at least reaches the transport as something visible."""
    plugin = ReflectAndRetryOnSilencePlugin(
        max_retries=2, throw_exception_if_retry_exceeded=False
    )

    results = [(await run(plugin, silent()))[0] for _ in range(4)]

    assert [bool(retry_calls(r)) for r in results] == [True, True, False, False]
    assert results[2] is not None
    assert results[2].error_code == NO_CONTENT_ERROR_CODE


@pytest.mark.asyncio
async def test_the_bookkeeping_does_not_grow_without_bound() -> None:
    """One dictionary entry per model call, and every call removes its own."""
    plugin = ReflectAndRetryOnSilencePlugin(max_retries=2)

    for _ in range(50):
        await run(plugin, spoken(partial=True), spoken())

    assert plugin._spoke == {}


def test_the_upstream_method_this_plugin_overrides_still_exists() -> None:
    """If ADK renames it, this subclass silently stops retrying anything."""
    assert hasattr(ReflectAndRetryModelPlugin, "_check_for_model_error")
    assert (
        ReflectAndRetryOnSilencePlugin._check_for_model_error
        is not ReflectAndRetryModelPlugin._check_for_model_error
    )
