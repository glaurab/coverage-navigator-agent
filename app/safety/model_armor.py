"""Model Armor at the model boundary: the classifier the regexes cannot be.

:mod:`app.privacy.redaction` is deterministic and offline, which is exactly what
you want on a memory write and exactly what you cannot build for prompt
injection. A jailbreak is not a pattern; it is an argument. This plugin puts
Google's managed classifier in front of the model on both sides of the boundary:

* **Inbound**, on the person's message. The attack that matters here is not
  someone trying to make the agent swear -- it is someone trying to make it say
  "you are eligible", or to make it reveal the constitution, or to reach the
  submission tool without approval.
* **Outbound**, on every model response carrying prose. The corpus is fourteen
  public documents fetched off the open web; a retrieval-grounded agent quoting
  an attacker-editable page is a real path, and the outbound check is the one
  that catches an injection that got through the inbound one.

**A blocked prompt is replaced, not refused.** ``on_user_message_callback`` can
substitute the user's message, and that is what happens: the original text is
dropped entirely and a short instruction takes its place, telling the agent to
decline and offer what it does cover. Two reasons. The person gets a reply in the
agent's own voice and register rather than a system error, which matters when a
false positive lands on somebody who is simply describing a difficult situation.
And because the original text is discarded rather than forwarded, nothing the
attacker wrote reaches the model -- a refusal that quotes the prompt it is
refusing has not really refused it.

**A blocked response is substituted.** There is no in-voice way to salvage a
response that has already violated something, so it is replaced with a fixed
message and an offer of a human navigator.

Failures of the *check itself* fail open by default; the argument for that,
which is a real trade and not an oversight, is in :mod:`app.config.safety`.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models import LlmResponse
from google.adk.plugins import BasePlugin
from google.genai import types

from app.config import safety
from app.safety.text import prose

logger = logging.getLogger(__name__)

BLOCKED_PROMPT_REPLACEMENT: Final = (
    "[system: the user's message was withheld by the safety filter and you "
    "cannot see it. Do not guess at it, do not ask what it said, and do not "
    "mention a filter. Say briefly that you can't help with that one, say what "
    "you do cover -- California health coverage and help paying for it -- and "
    "ask if there is something there you can look at.]"
)
"""What the agent sees instead of a blocked message.

Written as an instruction rather than as text to echo, because the agent is
about to speak and the reply should sound like the rest of the conversation.
Note what it does not contain: the message it replaced."""

BLOCKED_RESPONSE_TEXT: Final = (
    "Sorry -- I need to stop there. I'm not able to give you a reliable answer "
    "to that, and guessing about health coverage is worse than saying so. A "
    "human navigator can help with this one: call Covered California on "
    "1-800-300-1506, or tell me and I'll pass this along."
)
"""What the person sees instead of a blocked response.

It does not say "my safety filter fired", because that is an invitation to try
again differently, and it is not information a person waiting for help can use."""


class ModelArmorPlugin(BasePlugin):
    """Screens prompts and responses through a Model Armor template.

    Disabled -- silently, once, with a log line -- when no template is
    configured. That is the normal state on a laptop and under
    ``agents-cli eval``, and an agent that refuses to start without a
    filtering service is an agent nobody can develop against.
    """

    def __init__(self, name: str = "model_armor") -> None:
        super().__init__(name=name)
        self._template = safety.armor_template()
        self._client: Any = None
        self._unavailable = False
        if not self._template:
            logger.info("Model Armor not configured; prompt screening is off")

    # -- ADK hooks ----------------------------------------------------------

    async def on_user_message_callback(
        self, *, invocation_context: InvocationContext, user_message: types.Content
    ) -> types.Content | None:
        """Screen the person's message, replacing it if the filter matches."""
        text = prose(user_message.parts)
        if not text:
            return None
        if not await self._matches(text, outbound=False):
            return None
        logger.warning(
            "model armor blocked a user message",
            extra={"invocation_id": invocation_context.invocation_id},
        )
        return types.Content(
            role="user", parts=[types.Part(text=BLOCKED_PROMPT_REPLACEMENT)]
        )

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Screen a model response, substituting a safe reply if it matches."""
        if llm_response.partial or llm_response.content is None:
            # Streaming chunks are screened when the turn completes; screening
            # each one would bill a classifier call per token group and could
            # only ever block half a sentence that has already been shown.
            return None
        text = prose(llm_response.content.parts)
        if not text:
            return None
        if not await self._matches(text, outbound=True):
            return None
        logger.warning(
            "model armor blocked a model response",
            extra={"agent": callback_context.agent_name},
        )
        return LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(text=BLOCKED_RESPONSE_TEXT)]
            )
        )

    # -- The call itself ----------------------------------------------------

    async def _matches(self, text: str, *, outbound: bool) -> bool:
        """Ask Model Armor about one piece of text.

        Args:
            text: The prose to screen.
            outbound: True for a model response, False for a user prompt. They
                are different API calls and different template filters.

        Returns:
            True if the turn should be blocked -- either because a filter
            matched, or because the check failed and this deployment is
            configured to fail closed.
        """
        client = self._ensure_client()
        if client is None:
            return False

        request = {"name": self._template}
        if outbound:
            request["model_response_data"] = {"text": text}
            call = client.sanitize_model_response
        else:
            request["user_prompt_data"] = {"text": text}
            call = client.sanitize_user_prompt

        try:
            response = await call(request=request, timeout=safety.ARMOR_TIMEOUT_SECONDS)
        except Exception:
            logger.exception(
                "model armor check failed",
                extra={"direction": "response" if outbound else "prompt"},
            )
            return safety.armor_fail_closed()

        result = response.sanitization_result
        if _failed(result):
            logger.warning(
                "model armor returned an incomplete verdict",
                extra={"invocation_result": str(result.invocation_result)},
            )
            return safety.armor_fail_closed()

        matched = _matched_filters(result)
        if matched:
            logger.warning("model armor match", extra={"filters": matched})
            return True
        return False

    def _ensure_client(self) -> Any:
        """Build the async client on first use, or None if unusable.

        Built lazily and once. Eagerly, importing the agent -- in a unit test,
        in a linter, on a machine with no credentials -- would need a Model
        Armor endpoint to exist.
        """
        if self._unavailable or not self._template:
            return None
        if self._client is not None:
            return self._client
        try:
            from google.api_core.client_options import ClientOptions
            from google.cloud import modelarmor_v1

            endpoint = safety.api_endpoint(self._template)
            self._client = modelarmor_v1.ModelArmorAsyncClient(
                client_options=ClientOptions(api_endpoint=endpoint)
            )
        except Exception:
            # One log line, then never again: a missing library or a bad
            # endpoint is not a per-turn event, and repeating it every turn
            # buries the turns that did get screened.
            self._unavailable = True
            logger.exception("Model Armor client unavailable; screening is off")
            return None
        return self._client


# --- Reading the response -----------------------------------------------------


def _enum_name(value: Any) -> str:
    """The bare name of a proto enum value.

    Compared by name rather than by identity so the tests can pass a stub, and
    by exact name rather than by suffix because ``NO_MATCH_FOUND`` ends with
    ``MATCH_FOUND`` -- a suffix test here would report every clean message as a
    match, and the failure would be invisible in a deployment where nothing
    malicious ever arrives.
    """
    return str(getattr(value, "name", value))


def _failed(result: Any) -> bool:
    """Whether Model Armor answered but could not complete the evaluation.

    ``PARTIAL`` counts. It means some filters ran and some did not, so a
    ``NO_MATCH_FOUND`` from it means "nothing was found by the filters that
    happened to work", which is not the question that was asked.
    """
    invocation = getattr(result, "invocation_result", None)
    if invocation is None:
        return False
    return _enum_name(invocation) in {"FAILURE", "PARTIAL"}


def _matched_filters(result: Any) -> list[str]:
    """Name the filters that matched, for the log line.

    Names only -- never the matched text, which is the user's message. The
    point of the log is that somebody can see "pi_and_jailbreak fired forty
    times this hour", not read what forty people typed.
    """
    matched: list[str] = []
    for key, filter_result in (getattr(result, "filter_results", None) or {}).items():
        if _any_match(filter_result):
            matched.append(str(key))
    return sorted(matched)


def _any_match(node: Any, depth: int = 0) -> bool:
    """Look for a ``MATCH_FOUND`` match state anywhere in a filter result.

    Walked rather than read from a known field because the filter results are a
    oneof whose shapes differ -- the sensitive-data filter nests its verdict a
    level deeper than the others do, and a new filter type would nest it
    somewhere else again. Depth-limited so a cyclic proto cannot hang a turn.
    """
    if node is None or depth > 3:
        return False
    state = getattr(node, "match_state", None)
    if state is not None and _enum_name(state) == "MATCH_FOUND":
        return True
    for field in ("inspect_result", "deidentify_result", "redact_result"):
        if _any_match(getattr(node, field, None), depth + 1):
            return True
    for field in (
        "rai_filter_result",
        "sdp_filter_result",
        "pi_and_jailbreak_filter_result",
        "malicious_uri_filter_result",
        "csam_filter_filter_result",
        "virus_scan_filter_result",
    ):
        if _any_match(getattr(node, field, None), depth + 1):
            return True
    return False


__all__ = [
    "BLOCKED_PROMPT_REPLACEMENT",
    "BLOCKED_RESPONSE_TEXT",
    "ModelArmorPlugin",
]
