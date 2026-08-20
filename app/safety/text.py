"""One definition of "the part of a response a person would read".

Both safety plugins need it and they must agree: a filter that screens the
prose while a judge reads the prose plus a function call are checking two
different things, and the difference only shows up on the turn that matters.
"""

from __future__ import annotations

from google.genai import types


def prose(parts: list[types.Part] | None) -> str:
    """Join the user-visible text of a content block.

    Excluded, each for its own reason: thoughts are the model reasoning with
    itself and were never shown to anyone; function calls and responses are
    this system's own structured JSON, already schema-validated, and paying a
    classifier or a judge to review them checks our code rather than the model.

    Args:
        parts: The parts of a ``types.Content``, or None.

    Returns:
        The joined text, stripped. Empty when there is nothing a person would
        have read.
    """
    if not parts:
        return ""
    return "\n".join(
        part.text
        for part in parts
        if part.text
        and not part.thought
        and part.function_call is None
        and part.function_response is None
    ).strip()


__all__ = ["prose"]
