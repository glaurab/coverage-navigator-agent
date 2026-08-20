"""Retrying the turns where the model says nothing at all.

A malformed function call is a loud failure and ADK has a plugin for it. This
module is about the quiet one: the model returns successfully, with
``finish_reason: STOP``, no error, and no parts. Nothing to show. ADK drops the
event ("Skip the model response event if there is no content and no error
code"), the invocation ends, and the person who typed a question watches the
reply never arrive.

ADK already treats that as an error -- but only when it is *not* streaming.
``base_llm_flow`` turns a content-less STOP into ``MODEL_RETURNED_NO_CONTENT``
and explicitly excludes SSE, because under SSE a finish-only chunk legitimately
follows content that was streamed earlier. This agent serves over SSE, in the
playground, in the eval runner and in production, so it gets none of that
protection. :class:`ReflectAndRetryOnSilencePlugin` restores the same rule for
the streaming path and routes it into the retry plugin the app already runs.

**How it hooks in.** ``ReflectAndRetryModelPlugin`` decides what counts as a
model error in one small method and does everything else -- counting failures
per invocation, feeding the model reflection guidance, giving up cleanly -- in
machinery that is already tested. So this is a subclass that widens the
definition by exactly one case rather than a second retry loop running beside
the first. The unit tests pin the method it overrides, so an ADK upgrade that
renames it fails a test instead of silently disabling the retry.

**Why the "did it speak?" bookkeeping exists.** Whether a content-less response
means silence depends on how the stream was aggregated. With progressive SSE
streaming on (ADK's default) every chunk is marked partial and exactly one
aggregated response closes the call, so a content-less final response really
does mean the model produced nothing. With it off -- one environment variable
away -- the aggregator emits the merged text and *then* the raw finish chunk,
which carries no parts and is not marked partial. Treating that as silence would
retry a turn the person has already read. Hence the flag set in
``before_model_callback`` and cleared by the first non-partial response: if this
model call has already produced content, a later empty response is bookkeeping,
not silence. The flag is keyed by invocation, which is as fine-grained as this
tree needs -- every agent in it runs in sequence, and two model calls of one
invocation never overlap.

**Why partial responses stop here.** The same aggregation detail costs retries
on the failure ADK *does* handle. A malformed function call arrives as a chunk
marked partial and carrying ``finish_reason: MALFORMED_FUNCTION_CALL``, and then
again on the aggregate that closes the call; the base plugin counts every
response it is handed, so one malformed turn spends two retries. Two of
twenty-two golden cases were lost that way in a single run. Partial responses
therefore never reach the base plugin from here -- they update the bookkeeping
and stop -- so the retry budget is spent on turns rather than on chunks.

Being wrong in the safe direction matters more than being right every time. A
missed retry costs one silent turn, which is the status quo; a spurious retry
spends a model call re-answering a question the person has already had answered,
and shows them the answer twice.
"""

from __future__ import annotations

import logging

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import ReflectAndRetryModelPlugin

logger = logging.getLogger(__name__)

NO_CONTENT_ERROR_CODE = "MODEL_RETURNED_NO_CONTENT"
"""The code ADK itself uses for this failure on the non-streaming path.

Deliberately the same string: a run that hits this over SSE and a run that hits
it without should be one line in a log query, not two.
"""

NO_CONTENT_ERROR_MESSAGE = (
    "The model returned a successful response with no content. Produce a "
    "reply: either a message for the person or a tool call."
)

_MAX_TRACKED_CALLS = 1024
"""Cap on the in-flight bookkeeping, so a long-lived server cannot grow a
dictionary entry per invocation forever. Clearing it can only lose the "this
call already spoke" hint, which fails in the safe direction -- an empty
response then goes unretried, exactly as it did before this plugin existed."""


def has_no_content(llm_response: LlmResponse) -> bool:
    """Whether this response carries nothing the person or the flow can use."""
    content = llm_response.content
    return not (content and content.parts)


class ReflectAndRetryOnSilencePlugin(ReflectAndRetryModelPlugin):
    """``ReflectAndRetryModelPlugin``, plus the turns that come back empty."""

    def __init__(self, name: str = "reflect_retry_on_silence", **kwargs: object):
        super().__init__(name=name, **kwargs)  # type: ignore[arg-type]
        self._spoke: dict[str, bool] = {}

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        if len(self._spoke) > _MAX_TRACKED_CALLS:
            self._spoke.clear()
        self._spoke[callback_context.invocation_id] = False
        return await super().before_model_callback(
            callback_context=callback_context, llm_request=llm_request
        )

    def _check_for_model_error(self, *, llm_response: LlmResponse) -> bool:
        """True for ADK's model errors, and for a response with nothing in it.

        The response is mutated rather than wrapped, because the base class
        reads ``error_code`` and ``error_message`` off it both to build the
        reflection guidance and to hand back if the retries run out.
        """
        if super()._check_for_model_error(llm_response=llm_response):
            return True
        if llm_response.partial or llm_response.error_code:
            return False
        if llm_response.interrupted or llm_response.turn_complete:
            return False
        if not has_no_content(llm_response):
            return False
        logger.warning(
            "Model returned no content; retrying rather than leaving the turn "
            "silent (finish_reason=%s)",
            llm_response.finish_reason,
        )
        llm_response.error_code = NO_CONTENT_ERROR_CODE
        llm_response.error_message = NO_CONTENT_ERROR_MESSAGE
        return True

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        key = callback_context.invocation_id
        if llm_response.partial:
            if not has_no_content(llm_response):
                self._spoke[key] = True
            # Partial chunks are bookkeeping only and never reach the base
            # plugin. Under progressive SSE a malformed turn reports its
            # `error_code` twice -- once on the chunk, once on the aggregate
            # that closes the call -- and the base plugin counts both, so a
            # budget of two retries buys one. The aggregate always carries the
            # same code, so counting only the aggregate loses nothing.
            return None
        # The model call is over, so the flag is popped here rather than left
        # for the next call to overwrite.
        spoke = self._spoke.pop(key, True)
        if spoke and not llm_response.error_code and has_no_content(llm_response):
            # Content already went out on this call, so this is the
            # aggregator's trailing finish chunk, not a silent turn. An
            # `error_code` means it is neither -- that one goes to the base
            # plugin however much was said before it.
            return None
        return await super().after_model_callback(
            callback_context=callback_context, llm_response=llm_response
        )
