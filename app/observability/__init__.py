"""What this agent says about itself while it runs, and to whom.

Four things live here, and they are separate because they answer different
questions and fail in different ways.

:mod:`app.observability.logging` makes every log line in the process a JSON
object with Cloud Logging's field names and the current trace attached, so a
line in Logs Explorer sits under the request that produced it instead of beside
it. The rest of the codebase keeps using ``logging.getLogger(__name__)``; this
module changes how those lines are rendered, not how they are written, which is
the only version of "adopt structlog" that does not mean editing every module.

:mod:`app.observability.intent_outcome` writes two matched records per tool
call -- what the agent set out to do, and what happened -- joined by the
invocation id. A trace already shows that a tool ran and how long it took. What
it does not show is whether the run was what the agent intended, which is the
question you actually have when a turn goes wrong.

:mod:`app.observability.spans` adds the spans ADK does not: the corpus search,
the redaction pass, and the memory write that happens after the reply has
already been sent. The last one is the reason context propagation is in here at
all -- background work started from a request loses the trace unless something
carries it across.

:mod:`app.observability.completion_hook` is the one that would be a data
incident if it were missing. Prompt-response logging uploads whole prompts and
whole responses to GCS, and it does that regardless of
``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``, which governs spans and
events only. For an agent that collects income, immigration status and health
conditions, the stock configuration ships all of it to a bucket. So the upload
hook is wrapped in one that redacts first.
"""

from __future__ import annotations

from app.observability.intent_outcome import IntentOutcomePlugin
from app.observability.logging import configure_logging
from app.observability.spans import span

__all__ = ["IntentOutcomePlugin", "configure_logging", "span"]
