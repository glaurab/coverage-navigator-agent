"""Two matched records per action: what was intended, and what happened.

A trace tells you a tool ran and how long it took. The question you actually
have when a turn goes wrong is different: *was that what the agent meant to
do?* A screening that returns the wrong program because the eligibility tool was
called with a household of one, when intake had recorded four, looks identical
in a latency chart to one that worked. It looks obvious the moment the intended
call and the actual outcome are two rows you can put side by side.

So every tool call, every model call and every delegation writes a pair of
records joined by ``invocation_id``, each carrying a pseudonymous ``user``:

======================  ===============================================
``tool_intent``         agent, tool, redacted arguments, argument names
``tool_outcome``        status, ``error_code``, ``latency_ms``, shape of
                        the result
``model_intent``        agent, model, tool count, history length
``model_outcome``       finish reason, token usage, part kinds, latency
``delegation``          from-agent to to-agent -- the one place the
                        agent states an intention in words
======================  ===============================================

Five decisions worth stating.

**"Intent" is the call, not a rationale.** An earlier draft of the plan had this
capturing the agent's stated reason for each tool call. Getting that would mean
adding a ``reason`` parameter to every tool and paying tokens for the model to
narrate itself -- and what it narrates is unverifiable, which is the wrong kind
of telemetry. What is recorded instead is checkable: the agent that called, the
tool, and the arguments it chose. The one genuine statement of intent the model
does make is ``transfer_to_agent``, and that gets its own record.

**This plugin runs after redaction.** ``PiiArgumentPlugin`` is registered before
it, so by the time these arguments are logged they have already been through the
redactor. Position in the plugin list is doing real work here; see the ordering
comment in ``app/agent.py``.

**It never writes session state and never returns a value.** A state write in a
callback makes ADK emit a content-less event, which ``agents-cli eval run``
rejects outright -- so an observability plugin written the obvious way takes the
whole eval suite down. Every callback here returns ``None``, which also means it
can never alter the conversation it is describing.

**The person is a pseudonym.** Every record carries ``user``, so BigQuery can
answer "how many turns did one screening take" -- and it is
``HMAC-SHA256(salt, user_id)``, never the id the calling application supplied,
which for this agent is very likely a case number or an email address. See
:mod:`app.privacy.pseudonym`.

**Its bookkeeping is bounded.** Start times live in a dict keyed by invocation
and call, and a dict that only ever gets written to is a leak in a process that
serves nine conversations at a time for weeks. It is capped and evicted oldest
first; the cost of overflow is a missing ``latency_ms``, not a missing record.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any, Final

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools import BaseTool, ToolContext

from app.observability.spans import add_event
from app.privacy.pseudonym import pseudonymise

logger = logging.getLogger(__name__)

MAX_TRACKED_CALLS: Final = 512
"""In-flight calls whose start time is remembered.

``container_concurrency`` is 9 and a turn makes a handful of calls, so this is
roughly fifty turns of headroom -- far past the point where anything is still
in flight. It is a leak guard, not a capacity plan."""

TRANSFER_TOOL: Final = "transfer_to_agent"
"""ADK's delegation tool. Recorded as a delegation rather than as a tool call,
because "hand this to the eligibility screener" is the agent stating what it is
trying to do, which is the only place in the system that happens."""


class IntentOutcomePlugin(BasePlugin):
    """Writes paired intent and outcome records for tools, models and handoffs."""

    def __init__(
        self, name: str = "intent_outcome", max_tracked: int = MAX_TRACKED_CALLS
    ) -> None:
        """Create the plugin.

        Args:
            name: Plugin name, as ADK reports it.
            max_tracked: How many in-flight start times to remember at once.
        """
        super().__init__(name=name)
        self._max_tracked = max_tracked
        self._started: OrderedDict[str, float] = OrderedDict()

    # --- tools -----------------------------------------------------------

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> None:
        """Record what the agent is about to do.

        Args:
            tool: The tool about to run.
            tool_args: Its arguments, already redacted by the plugin ahead of
                this one.
            tool_context: ADK's tool context. Read, never written.

        Returns:
            None, always. This plugin observes and does not intervene.
        """
        invocation_id = getattr(tool_context, "invocation_id", "") or ""
        agent = getattr(tool_context, "agent_name", "") or ""
        user = _user(tool_context)
        self._mark(_key(invocation_id, tool.name, tool_context))

        if tool.name == TRANSFER_TOOL:
            target = str(tool_args.get("agent_name", "")) if tool_args else ""
            logger.info(
                "delegation",
                extra={
                    "record": "delegation",
                    "invocation_id": invocation_id,
                    "user": user,
                    "from_agent": agent,
                    "to_agent": target,
                },
            )
            add_event("delegation", from_agent=agent, to_agent=target)
            return None

        logger.info(
            "tool intent",
            extra={
                "record": "tool_intent",
                "invocation_id": invocation_id,
                "user": user,
                "agent": agent,
                "tool": tool.name,
                "argument_names": sorted(tool_args or {}),
                "arguments": tool_args,
            },
        )
        add_event(
            "tool.intent",
            tool=tool.name,
            agent=agent,
            argument_count=len(tool_args or {}),
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> None:
        """Record what came back, and how long it took.

        Args:
            tool: The tool that ran.
            tool_args: The arguments it ran with.
            tool_context: ADK's tool context. Read, never written.
            result: The tool's result envelope.

        Returns:
            None, always.
        """
        invocation_id = getattr(tool_context, "invocation_id", "") or ""
        latency_ms = self._elapsed(_key(invocation_id, tool.name, tool_context))
        status, error_code = _verdict(result)

        logger.info(
            "tool outcome",
            extra={
                "record": "tool_outcome",
                "invocation_id": invocation_id,
                "user": _user(tool_context),
                "agent": getattr(tool_context, "agent_name", "") or "",
                "tool": tool.name,
                "status": status,
                "error_code": error_code,
                "latency_ms": latency_ms,
                "result_summary": _summarise(result),
            },
        )
        add_event(
            "tool.outcome",
            tool=tool.name,
            status=status,
            error_code=error_code,
            latency_ms=latency_ms,
        )
        return None

    # --- models ----------------------------------------------------------

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> None:
        """Record the shape of the request going to the model.

        Args:
            callback_context: The calling agent's context.
            llm_request: The request about to be sent. Only counted, never
                quoted -- its contents are the conversation.

        Returns:
            None, always.
        """
        invocation_id = getattr(callback_context, "invocation_id", "") or ""
        agent = getattr(callback_context, "agent_name", "") or ""
        self._mark(f"model:{invocation_id}:{agent}")

        logger.info(
            "model intent",
            extra={
                "record": "model_intent",
                "invocation_id": invocation_id,
                "user": _user(callback_context),
                "agent": agent,
                "model": getattr(llm_request, "model", None),
                "message_count": len(getattr(llm_request, "contents", None) or ()),
                "tool_count": len(_declared_tools(llm_request)),
            },
        )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> None:
        """Record what the model produced, by shape and by cost.

        Args:
            callback_context: The calling agent's context.
            llm_response: The response. Token counts and part kinds are
                recorded; the text is not.

        Returns:
            None, always.
        """
        invocation_id = getattr(callback_context, "invocation_id", "") or ""
        agent = getattr(callback_context, "agent_name", "") or ""
        # Partial responses are streaming chunks of one call, not separate
        # calls. Timing them would report the latency of a token.
        if getattr(llm_response, "partial", False):
            return None

        usage = getattr(llm_response, "usage_metadata", None)
        logger.info(
            "model outcome",
            extra={
                "record": "model_outcome",
                "invocation_id": invocation_id,
                "user": _user(callback_context),
                "agent": agent,
                "latency_ms": self._elapsed(f"model:{invocation_id}:{agent}"),
                "finish_reason": _name_of(getattr(llm_response, "finish_reason", None)),
                "part_kinds": _part_kinds(llm_response),
                "error_code": _name_of(getattr(llm_response, "error_code", None)),
                "prompt_tokens": getattr(usage, "prompt_token_count", None),
                "response_tokens": getattr(usage, "candidates_token_count", None),
                "total_tokens": getattr(usage, "total_token_count", None),
            },
        )
        return None

    # --- agents ----------------------------------------------------------

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> None:
        """Note that an agent finished, so a turn's path is reconstructible.

        Args:
            agent: The agent that has just run.
            callback_context: Its context.

        Returns:
            None, always.
        """
        logger.debug(
            "agent finished",
            extra={
                "record": "agent_finished",
                "invocation_id": getattr(callback_context, "invocation_id", "") or "",
                "agent": agent.name,
            },
        )
        return None

    # --- bookkeeping -----------------------------------------------------

    def _mark(self, key: str) -> None:
        """Remember when something started, evicting the oldest if full."""
        self._started[key] = time.monotonic()
        self._started.move_to_end(key)
        while len(self._started) > self._max_tracked:
            self._started.popitem(last=False)

    def _elapsed(self, key: str) -> int | None:
        """Milliseconds since :meth:`_mark`, or None if the start was evicted."""
        started = self._started.pop(key, None)
        if started is None:
            return None
        return int((time.monotonic() - started) * 1000)


def _user(context: Any) -> str | None:
    """The pseudonymous key for whoever is on the other end.

    Read defensively: ``user_id`` is a public property on ADK's contexts, but
    this plugin also runs against the stubs in the eval runner, and a missing
    attribute must cost a field rather than a turn.

    Args:
        context: A tool or callback context.

    Returns:
        A ``u_``-prefixed pseudonym, or None when there is no id to hash.
    """
    return pseudonymise(getattr(context, "user_id", None))


def _key(invocation_id: str, tool_name: str, tool_context: ToolContext) -> str:
    """Identify one tool call.

    The function-call id is included when ADK provides one, because a single
    turn can call the same tool twice -- two counties, two programs -- and a key
    of invocation plus tool name would have the second call's outcome consume
    the first call's start time.

    Args:
        invocation_id: The turn.
        tool_name: The tool.
        tool_context: Carries ``function_call_id`` in current ADK versions.

    Returns:
        A key unique to this call.
    """
    call_id = getattr(tool_context, "function_call_id", "") or ""
    return f"tool:{invocation_id}:{tool_name}:{call_id}"


def _verdict(result: Any) -> tuple[str, str | None]:
    """Reduce a tool result to a status and an error code.

    Every tool here returns the envelope from :mod:`app.schemas.common`, but
    ADK also delivers results from tools this agent did not write -- the
    built-in transfer tool, for one -- so an unrecognised shape is reported as
    ``unknown`` rather than assumed to be a success.

    Args:
        result: Whatever the tool returned.

    Returns:
        A pair of status string and error code, the latter None on success.
    """
    if not isinstance(result, dict):
        return "unknown", None
    status = result.get("status")
    if status == "error":
        return "error", str(result.get("error_code") or "UNSPECIFIED")
    if status == "success":
        return "success", None
    return "unknown", None


def _summarise(result: Any) -> dict[str, Any]:
    """Describe a result without reproducing it.

    Keys and counts only. The values are the case record -- income, ages,
    immigration status -- and this record exists to be queryable in BigQuery,
    which is precisely where they must not be.

    Args:
        result: Whatever the tool returned.

    Returns:
        A small dict of shape information.
    """
    if not isinstance(result, dict):
        return {"type": type(result).__name__}
    data = result.get("data")
    return {
        "data_keys": sorted(data) if isinstance(data, dict) else [],
        "note_count": len(result.get("notes") or ()),
        "citation_count": len(result.get("citations") or ()),
    }


def _declared_tools(llm_request: Any) -> list[str]:
    """Names of the tools offered on a request, or an empty list."""
    tools = getattr(llm_request, "tools_dict", None)
    if isinstance(tools, dict):
        return sorted(tools)
    return []


def _part_kinds(llm_response: Any) -> list[str]:
    """Which kinds of part a response carried -- text, call, response, thought.

    The kinds are the diagnostic: a response with no parts at all is the
    malformed-function-call turn ``ReflectAndRetryModelPlugin`` exists for, and
    it is invisible in a latency chart.
    """
    content = getattr(llm_response, "content", None)
    kinds: list[str] = []
    for part in getattr(content, "parts", None) or ():
        if getattr(part, "function_call", None) is not None:
            kinds.append("function_call")
        elif getattr(part, "function_response", None) is not None:
            kinds.append("function_response")
        elif getattr(part, "thought", False):
            kinds.append("thought")
        elif getattr(part, "text", None):
            kinds.append("text")
        else:
            kinds.append("other")
    return kinds


def _name_of(value: Any) -> str | None:
    """Render an enum-ish value as its name, or None."""
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


__all__ = ["MAX_TRACKED_CALLS", "TRANSFER_TOOL", "IntentOutcomePlugin"]
