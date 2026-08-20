"""Checks that the prompts name things that actually exist.

Instructions are prose, so nothing stops them referring to a tool that was
renamed, an agent that was never wired up, or an enum value the tool rejects.
Every one of those fails at runtime as a tool error the user experiences as the
agent being confused, and none of them fails at import.

This is not hypothetical. A first draft of the intake instruction told the agent
to summarise immigration status as "all citizens" or "mixed status household";
``ImmigrationStatus`` accepts neither, so every intake call would have failed
validation. The convention that makes it checkable: anything the prompts name
that must exist elsewhere in the system is written in `backticks`.
"""

from __future__ import annotations

import enum
import re

import pytest

from app.config import instructions, state_keys
from app.schemas.common import ErrorCode, ToolFailure, ToolSuccess
from app.schemas.eligibility import SCREENING_DISCLAIMER, FindingStatus
from app.tools import ALL_TOOLS
from app.tools.guardrails import _COERCED_ENUMS

INSTRUCTIONS = {
    name: getattr(instructions, name)
    for name in instructions.__all__
    if isinstance(getattr(instructions, name), str)
}

AGENT_NAMES = frozenset(
    {
        "coverage_navigator_coordinator",
        "household_intake_agent",
        "eligibility_screener_agent",
        "program_researcher_agent",
        "application_package_pipeline",
        "document_checklist_builder",
        "application_form_drafter",
        "application_quality_critic",
        "draft_review_loop",
        "submission_agent",
    }
)

TOOL_NAMES = frozenset(tool.__name__ for tool in ALL_TOOLS) | {"exit_loop"}

_ALL_ENUMS: tuple[type[enum.Enum], ...] = (
    *_COERCED_ENUMS.values(),
    ErrorCode,
    FindingStatus,
)

# ``__members__.values()`` rather than iterating the class: ty does not model
# EnumMeta.__iter__ for StrEnum subclasses and reports the class as not iterable.
ENUM_VALUES = frozenset(
    member.value
    for enum_type in _ALL_ENUMS
    for member in enum_type.__members__.values()
)

ENVELOPE_FIELDS = frozenset(
    set(ToolSuccess.model_fields) | set(ToolFailure.model_fields) | {'status: "error"'}
)
"""Field names of the result envelope. Prompts name these when telling an agent
how to read a tool failure, so a rename of ``human_message`` must break here."""

STATE_KEYS = frozenset(
    value
    for name, value in vars(state_keys).items()
    if name.isupper() and isinstance(value, str)
)

TOOL_ARGUMENTS = frozenset(
    {
        "program_ids",
        "reported_annual_income_usd",
        "program_basis",
        "summary_for_navigator",
    }
)

VOCABULARY = (
    AGENT_NAMES
    | TOOL_NAMES
    | ENUM_VALUES
    | ENVELOPE_FIELDS
    | STATE_KEYS
    | TOOL_ARGUMENTS
)

_BACKTICKED = re.compile(r"`([^`]+)`")


@pytest.mark.parametrize("name", sorted(INSTRUCTIONS), ids=sorted(INSTRUCTIONS))
def test_backticked_names_all_exist(name: str) -> None:
    """Every `backticked` identifier in a prompt must be a real thing."""
    unknown = {
        token
        for token in _BACKTICKED.findall(INSTRUCTIONS[name])
        if token not in VOCABULARY
    }
    assert not unknown, (
        f"{name} refers to {sorted(unknown)}, which are not tools, agents, enum "
        "values, state keys or documented tool arguments. Either the prompt is "
        "wrong or the reference was renamed."
    )


def test_the_agents_the_coordinator_routes_to_are_named_exactly() -> None:
    """A misspelt sub-agent name is a route that silently never fires."""
    routed = set(_BACKTICKED.findall(instructions.COORDINATOR_INSTRUCTION))
    # The coordinator also names state keys, when telling itself what to read
    # before routing. Anything else in backticks is a typo.
    assert routed <= AGENT_NAMES | STATE_KEYS
    assert "household_intake_agent" in routed
    assert "submission_agent" in routed


def test_the_constitution_carries_the_screening_disclaimer_verbatim() -> None:
    """If the disclaimer text changes, the constitution must change with it."""
    assert SCREENING_DISCLAIMER in instructions.CONSTITUTION


@pytest.mark.parametrize("name", sorted(INSTRUCTIONS), ids=sorted(INSTRUCTIONS))
def test_no_instruction_is_accidentally_empty(name: str) -> None:
    assert len(INSTRUCTIONS[name].strip()) > 200
