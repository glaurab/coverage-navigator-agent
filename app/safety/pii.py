"""The last deterministic gate before a tool argument becomes a record.

Constitution rule 4 tells every agent not to put a name, a date of birth, an
address or an identifier into a tool call. That rule is in the prompt, and a
prompt is advice: the model is talking to somebody who volunteers "I'm calling
about my daughter, her MRN is 4471102", and the helpful thing to do with a
detail somebody just gave you is to pass it along.

This plugin makes the rule true rather than requested. Every string argument of
every tool call is run through :func:`app.privacy.redact` before the tool sees
it, and a match is replaced in place.

**Why arguments and not results.** Tool arguments are the point at which free
text becomes a record. They are validated into Pydantic models, written to
session state, carried into the application package, and -- because
``BigQueryAgentAnalyticsPlugin`` logs tool calls -- copied into BigQuery. A
result is this system's own output and is built from data that already passed
here.

**Redacted, not rejected.** A tool call carrying a phone number is not an attack
and refusing it teaches the model nothing; it is a person trying to get help,
through a model being conversational. The argument is cleaned and the call
proceeds, so the screening completes and the identifier does not propagate.

**One deliberate consequence, worth naming.** ``escalate_to_human_navigator``
takes a summary, and redaction means a navigator will not receive a callback
number through this path. That reads like a loss until you ask where the number
would have come from -- the agent never asks for one, and rule 4 says it must
not keep one it is given. A handoff that quietly accumulates contact details is
the thing this design exists to avoid; the navigator gets the case, and the
person's details come from the person.

Nothing here is a classifier and nothing here calls the network. The redactor's
limits (:mod:`app.privacy.redaction`) are this plugin's limits.
"""

from __future__ import annotations

import logging
from typing import Any

from google.adk.plugins import BasePlugin
from google.adk.tools import BaseTool, ToolContext

from app.privacy.redaction import redact_tree

logger = logging.getLogger(__name__)


class PiiArgumentPlugin(BasePlugin):
    """Redacts direct identifiers out of tool arguments before the tool runs."""

    def __init__(self, name: str = "pii_arguments") -> None:
        super().__init__(name=name)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Clean the arguments, or leave them alone if there was nothing to clean.

        Args:
            tool: The tool about to run.
            tool_args: Its arguments, as the model produced them.
            tool_context: ADK's tool context. Unused -- deliberately: writing
                a counter to state here would emit a content-less event, which
                ``agents-cli eval run`` rejects. The log line is the record.

        Returns:
            A cleaned copy of the arguments when anything was redacted, or None
            to let the original arguments through untouched.
        """
        cleaned, counts = redact_tree(tool_args)
        if not counts:
            return None
        logger.warning(
            "redacted identifiers out of a tool call",
            extra={"tool": tool.name, "categories": counts},
        )
        return cleaned


__all__ = ["PiiArgumentPlugin"]
