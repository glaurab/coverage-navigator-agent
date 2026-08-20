"""Constitution rule 4, made true rather than requested.

Every agent is told not to put a name, a date of birth, an address or an
identifier into a tool call. That is in the prompt, and a prompt is advice: a
person volunteers "her MRN is 4471102", and the obliging thing to do with a
detail somebody just gave you is to pass it along.

Tool arguments are the point at which free text becomes a record -- they are
validated into models, written into session state, carried into the application
package, and logged to BigQuery by the analytics plugin. So this is the place
the rule has to hold without the model's cooperation.

What the tests here pin, beyond the obvious: arguments nest, so a redactor that
only looked at top-level strings would ship with a documented bypass; clean
calls must return None rather than a rebuilt copy, because the tool arguments
the model produced are the ones ADK should carry; and the plugin must not touch
``tool_context``, since a state write in a callback emits a content-less event
and ``agents-cli eval run`` rejects those outright.

What this plugin *is* is the redactor in :mod:`app.privacy.redaction`, applied
at a boundary. Its recall is tested there, at length. Here we test the boundary.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from app.safety.pii import PiiArgumentPlugin


class _Tool:
    def __init__(self, name: str = "record_household_profile") -> None:
        self.name = name


class _NoContext:
    """A tripwire. The plugin is given a tool context and must ignore it.

    Reading ``state`` here would be a one-line convenience that takes down the
    whole eval suite, and the failure would surface as "Malformed agent event:
    missing content" from a command nobody would connect to this file."""

    def __getattr__(self, item: str) -> Any:  # pragma: no cover - tripwire
        raise AssertionError(
            f"PiiArgumentPlugin touched tool_context.{item}; a state write in a "
            "callback emits a content-less event and agents-cli eval rejects it"
        )


async def _run(args: dict[str, Any], tool: _Tool | None = None) -> dict | None:
    return await PiiArgumentPlugin().before_tool_callback(
        tool=tool or _Tool(),
        tool_args=args,
        tool_context=_NoContext(),
    )


@pytest.mark.asyncio
async def test_a_clean_call_is_passed_through_untouched():
    """None, not a copy. ADK carries the model's own arguments when nothing
    needed changing, so a no-op rebuild is a chance to differ for no reason."""
    assert (
        await _run({"household_size": 4, "county": "Fresno", "income": 2350.0}) is None
    )


@pytest.mark.asyncio
async def test_an_identifier_in_a_summary_is_redacted():
    result = await _run(
        {"summary": "Caller's MRN is 4471102 and she can be reached at 559-555-0134."}
    )
    assert result is not None
    assert "4471102" not in result["summary"]
    assert "559-555-0134" not in result["summary"]


@pytest.mark.asyncio
async def test_the_call_still_happens():
    """Redacted, not rejected. A tool call carrying a phone number is not an
    attack -- it is a person getting help through a model being conversational.
    The screening completes; the number does not propagate."""
    result = await _run({"county": "Kern", "notes": "call me on 559-555-0134"})
    assert result is not None
    assert result["county"] == "Kern"
    assert "559-555-0134" not in result["notes"]


@pytest.mark.asyncio
async def test_nested_arguments_are_reached():
    """Tool arguments are not flat. A list of notes and a nested object are
    both normal shapes here."""
    result = await _run(
        {
            "household": {
                "members": [
                    {"note": "DOB 03/14/1988"},
                    {"note": "no issues"},
                ],
                "contact": {"deep": {"deeper": ["email me at a@b.com"]}},
            }
        }
    )
    assert result is not None
    assert "03/14/1988" not in str(result)
    assert "a@b.com" not in str(result)


@pytest.mark.asyncio
async def test_non_string_arguments_survive_their_types():
    """Redaction runs on strings. A household size that came back as "4" would
    fail Pydantic validation on the other side of this callback."""
    result = await _run(
        {
            "household_size": 4,
            "income": 2350.5,
            "pregnant": True,
            "spouse": None,
            "ages": [31, 8, 4],
            "notes": "reach me at a@b.com",
        }
    )
    assert result is not None
    assert result["household_size"] == 4
    assert result["income"] == 2350.5
    assert result["pregnant"] is True
    assert result["spouse"] is None
    assert result["ages"] == [31, 8, 4]


@pytest.mark.asyncio
async def test_the_depth_limit_is_a_real_limit_and_is_written_down():
    """The recursion guard stops at ten levels, and this pins what that costs.

    Inside the limit a string is redacted. Past it the walk stops and the
    argument goes through as it came -- a documented hole, not a hidden one.
    It is left as a hole on purpose: the deepest tool schema in this system is
    three levels, so anything at eleven is not a real argument tree, and the
    alternative -- unbounded recursion over model-supplied JSON -- is a way to
    hang a turn. Widen the guard if a tool ever nests deeper; do not remove it.
    """

    def nest(levels: int) -> dict[str, Any]:
        args: dict[str, Any] = {"note": "email a@b.com"}
        for _ in range(levels):
            args = {"nested": args}
        return args

    inside = await _run(nest(5))
    assert inside is not None
    assert "a@b.com" not in str(inside)

    beyond = await _run(nest(15))
    assert beyond is None


@pytest.mark.asyncio
async def test_the_escalation_summary_loses_the_callback_number():
    """A deliberate consequence, tested so it stays deliberate.

    A navigator will not get a phone number through this path. That reads like
    a loss until you ask where the number came from: the agent never asks for
    one, and rule 4 says it must not keep one it is given. The navigator gets
    the case; the person's details come from the person."""
    result = await _run(
        {"summary": "Please call Ms. Ruiz back on (559) 555-0134 about her appeal."},
        _Tool("escalate_to_human_navigator"),
    )
    assert result is not None
    assert "555-0134" not in result["summary"]
    assert "appeal" in result["summary"]


@pytest.mark.asyncio
async def test_a_redaction_is_logged_with_categories_and_not_content(caplog):
    """The log has to be usable by someone watching for a leak, and must not
    itself become the leak."""
    with caplog.at_level(logging.WARNING):
        await _run({"summary": "email a@b.com"})
    record = next(r for r in caplog.records if "redacted identifiers" in r.message)
    assert record.tool == "record_household_profile"
    assert record.categories == {"email": 1}
    assert "a@b.com" not in record.getMessage()


@pytest.mark.asyncio
async def test_a_clean_call_is_not_logged(caplog):
    with caplog.at_level(logging.WARNING):
        await _run({"county": "Fresno"})
    assert not [r for r in caplog.records if "redacted identifiers" in r.message]


@pytest.mark.asyncio
async def test_the_original_arguments_are_not_mutated():
    """The cleaned copy is what the tool receives; the caller's dict is not
    ours to rewrite in place."""
    args = {"summary": "email a@b.com"}
    result = await _run(args)
    assert args == {"summary": "email a@b.com"}
    assert result != args
