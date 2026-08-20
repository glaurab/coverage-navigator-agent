"""The completion hook that redacts before the prompt log leaves the process.

This is the module that would be a data-protection incident if it did not
exist, so the mechanism is worth stating plainly.

When ``LOGS_BUCKET_NAME`` and ``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK`` are
set -- which is how the Terraform in ``deployment/`` deploys this agent, and how
the observability guide says to deploy any agent -- the GenAI instrumentation
calls a hook on every model call with the **full, verbatim** input messages,
output messages and system instruction, and the stock ``upload`` hook writes all
of it to GCS, from where a BigQuery external table reads it. Two things about
that surprise people:

* It ignores ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``. That
  setting governs spans and events. Setting it to ``NO_CONTENT``, as this
  deployment does, keeps content out of traces and does nothing at all to the
  upload.
* It is the *whole* conversation each turn, not the delta.

For an agent whose subject matter is household income, immigration status,
pregnancy and hospital bills, that is the most sensitive text in the system
landing in a bucket with an analytics table on top of it.

:class:`RedactingCompletionHook` wraps the real hook and runs
:func:`app.privacy.redact_tree` over everything first: text parts, reasoning
parts, tool-call arguments and tool-call responses. What reaches GCS is
structurally identical -- same messages, same roles, same parts, same refs -- so
the BigQuery schema, the completions view and every query written against them
still work. Only the identifiers are gone.

Three boundaries, stated because each is a deliberate choice:

**Copies, never edits.** The message objects belong to the instrumentation,
which is still using them to build the span it will export next. Redacting in
place would put the cleaned text in the trace too, which sounds like a bonus
until you notice it also means this hook can change what the *span* says --
telemetry mutating telemetry. Every part is rebuilt with ``dataclasses.replace``.

**Blobs, files and URIs pass through untouched.** They carry no free text to
redact. A URI could in principle contain something, but the ones this agent
produces are ``gs://`` corpus paths, and a redactor that mangled them would
break citation debugging to fix a hazard that is not present.

**A failure here drops the upload rather than uploading raw text.** If the walk
throws on some shape not anticipated, the hook logs and returns without calling
the delegate. Losing an observability record is recoverable; writing an
unredacted transcript to a bucket is not.

Registered as the ``redacting-upload`` entry point in ``pyproject.toml`` and
selected with ``OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK=redacting-upload``.
That indirection is not decoration: the hook is loaded by name from an entry
point group, inside instrumentation this code never calls, so an import is not
enough -- the package has to advertise it.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

from opentelemetry.util.genai import types
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    _NoOpCompletionHook,
)

from app.observability.spans import span
from app.privacy.redaction import redact_tree

logger = logging.getLogger(__name__)

TEXTUAL_FIELDS = ("content",)
"""Part attributes holding prose. ``Text`` and ``Reasoning`` both use
``content``; keeping this a tuple means a new prose-bearing part type is one
line rather than a new branch."""


class RedactingCompletionHook(CompletionHook):
    """Redacts a completion, then hands it to the hook that uploads it."""

    def __init__(self, delegate: CompletionHook) -> None:
        """Wrap another hook.

        Args:
            delegate: The hook that does the actual work -- in production the
                fsspec uploader. Injected rather than constructed here so a
                test can assert on exactly what would have been written.
        """
        self._delegate = delegate

    def on_completion(
        self,
        *,
        inputs: list[types.InputMessage] | None = None,
        outputs: list[types.OutputMessage] | None = None,
        system_instruction: list[types.MessagePart] | None = None,
        tool_definitions: list[types.ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> None:
        """Clean a completion and pass it on.

        Args:
            inputs: The prompt messages.
            outputs: The model's messages.
            system_instruction: The system instruction parts. Redacted too --
                it is this agent's own text and should be clean, but "should
                be" is not a control.
            tool_definitions: Tool schemas. Passed through: they are this
                repository's own declarations, identical on every call, and
                the uploader hashes them to deduplicate, so rewriting them
                would defeat that for no gain.
            **kwargs: ``span`` and ``log_record``, forwarded untouched. Taken
                as kwargs rather than named because the protocol's parameter is
                called ``span``, which is also this module's tracing helper,
                and shadowing it inside the one function that uses it is how a
                subtle bug gets written.

        Returns:
            None.
        """
        try:
            with span("redact", target="completion_hook") as current:
                cleaned_inputs, in_counts = _redact_messages(inputs)
                cleaned_outputs, out_counts = _redact_messages(outputs)
                cleaned_system, sys_counts = _redact_parts(system_instruction)
                counts = _merge(in_counts, out_counts, sys_counts)
                current.set_attribute("redact.categories", sorted(counts))
                current.set_attribute("redact.total", sum(counts.values()))
        except Exception:
            logger.exception(
                "completion redaction failed; dropping the upload rather than "
                "writing unredacted content"
            )
            return

        if counts:
            logger.info(
                "redacted before completion upload",
                extra={"record": "completion_redaction", "categories": counts},
            )

        try:
            self._delegate.on_completion(
                inputs=cleaned_inputs,
                outputs=cleaned_outputs,
                system_instruction=cleaned_system,
                tool_definitions=tool_definitions,
                **kwargs,
            )
        except Exception:
            # The stock uploader already swallows its own errors; this is for
            # anything else that ends up behind this wrapper.
            logger.exception("completion upload failed")


def _redact_messages(messages: Any) -> tuple[list[Any], dict[str, int]]:
    """Redact every part of every message, returning new message objects.

    Args:
        messages: Input or output messages, or None.

    Returns:
        The cleaned messages and a per-category tally.
    """
    if not messages:
        return list(messages or ()), {}
    cleaned: list[Any] = []
    counts: dict[str, int] = {}
    for message in messages:
        parts, part_counts = _redact_parts(getattr(message, "parts", None))
        counts = _merge(counts, part_counts)
        cleaned.append(_replace(message, parts=parts))
    return cleaned, counts


def _redact_parts(parts: Any) -> tuple[list[Any], dict[str, int]]:
    """Redact a list of message parts.

    Args:
        parts: Message parts, or None.

    Returns:
        The cleaned parts and a per-category tally.
    """
    if not parts:
        return list(parts or ()), {}
    cleaned: list[Any] = []
    counts: dict[str, int] = {}
    for part in parts:
        replacement, part_counts = _redact_part(part)
        counts = _merge(counts, part_counts)
        cleaned.append(replacement)
    return cleaned, counts


def _redact_part(part: Any) -> tuple[Any, dict[str, int]]:
    """Redact one part according to what it carries.

    Args:
        part: A ``Text``, ``Reasoning``, ``ToolCall``, ``ToolCallResponse`` or
            binary part.

    Returns:
        The cleaned part -- the original object when there was nothing to clean
        -- and a per-category tally.
    """
    counts: dict[str, int] = {}
    changes: dict[str, Any] = {}

    for field in TEXTUAL_FIELDS:
        value = getattr(part, field, None)
        if isinstance(value, str) and value:
            cleaned, hits = redact_tree(value)
            counts = _merge(counts, hits)
            changes[field] = cleaned

    # Tool arguments and tool responses are JSON-ish trees, and both have
    # already been through the argument redactor on the way in -- but only for
    # tools this agent declares. This is the backstop for everything else.
    for field in ("arguments", "response"):
        if hasattr(part, field):
            cleaned, hits = redact_tree(getattr(part, field))
            counts = _merge(counts, hits)
            changes[field] = cleaned

    if not changes:
        return part, counts
    return _replace(part, **changes), counts


def _replace(obj: Any, **changes: Any) -> Any:
    """Copy a dataclass with fields replaced, tolerating a non-dataclass.

    The GenAI message models are dataclasses today. If a future release makes
    them something else, an unredacted upload is the wrong failure -- so an
    object this cannot copy raises, and :meth:`RedactingCompletionHook.on_completion`
    turns that into a dropped upload.

    Args:
        obj: The object to copy.
        **changes: Fields to replace.

    Returns:
        A new object of the same type.

    Raises:
        TypeError: If ``obj`` is not a dataclass instance.
    """
    return dataclasses.replace(obj, **changes)


def _merge(*tallies: dict[str, int]) -> dict[str, int]:
    """Sum per-category counts."""
    total: dict[str, int] = {}
    for tally in tallies:
        for category, hits in tally.items():
            total[category] = total.get(category, 0) + hits
    return total


def redacting_upload_hook() -> CompletionHook:
    """Entry-point factory: the stock uploader, wrapped in the redactor.

    Reuses the upstream factory rather than re-reading
    ``OTEL_INSTRUMENTATION_GENAI_UPLOAD_*`` here, so the base path, format and
    queue size keep whatever semantics upstream gives them. If the uploader
    cannot be configured it returns its own no-op, and wrapping a no-op is
    harmless -- but pointless, so it is returned unwrapped and the reason is
    logged, which is a much clearer signal in a deployment than a redactor
    reporting work it did on data nobody stored.

    Returns:
        A completion hook, always. Never raises -- a hook that fails to load
        takes the model call down with it.
    """
    try:
        from opentelemetry.util.genai._upload import (
            upload_completion_hook,
        )

        delegate = upload_completion_hook()
    except Exception:
        logger.exception("could not build the upload completion hook; using no-op")
        return _NoOpCompletionHook()

    if isinstance(delegate, _NoOpCompletionHook):
        logger.warning(
            "prompt-response upload is not configured; completions will not be "
            "written anywhere, redacted or otherwise"
        )
        return delegate

    logger.info("prompt-response uploads will be redacted before they are written")
    return RedactingCompletionHook(delegate)


__all__ = ["RedactingCompletionHook", "redacting_upload_hook"]
