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

"""Checks on the A2A agent card: what it publishes, and that serving it twice
gives the same card twice.

``AgentCardBuilder`` describes each agent's model skill with that agent's
instruction, verbatim. That is a reasonable default for a scaffolded agent
whose instruction is a sentence, and the wrong one here: this agent's
instructions are the routing table, the session state keys, the sub-agent names
and the numbered constitution. The card is served at a well-known URL and
handed to registries -- publishing is what it is for -- so anything on it is
disclosed by design.

The second concern is that ``create_agent_card_routes`` passes the modifier the
one long-lived card object and serialises what it returns, so a modifier that
edits in place edits every later response. Both properties are here because
both were true of a card served in production, and neither needs a deployment
to test.
"""

from __future__ import annotations

import pytest
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from google.adk.agents import BaseAgent

from app.agent import root_agent
from app.app_utils.a2a import (
    _agent_descriptions,
    _card_modifier,
    _summarise_instruction_skills,
)
from app.config import instructions


def _agents(agent: BaseAgent) -> list[BaseAgent]:
    """Flatten the agent tree.

    Args:
        agent: The root agent.

    Returns:
        Every agent in the tree, root first.
    """
    found = [agent]
    for sub_agent in agent.sub_agents or []:
        found.extend(_agents(sub_agent))
    return found


def _skill(skill_id: str, tags: list[str], description: str) -> AgentSkill:
    """Build a skill the way ``AgentCardBuilder`` does.

    Args:
        skill_id: The skill id.
        tags: The skill tags; ``tools`` marks a tool skill.
        description: The description to start with.

    Returns:
        A skill.
    """
    return AgentSkill(id=skill_id, name=skill_id, description=description, tags=tags)


def _card(skills: list[AgentSkill]) -> AgentCard:
    """Build a minimal card around some skills.

    Args:
        skills: The skills to put on it.

    Returns:
        A card whose name is the root agent's.
    """
    return AgentCard(
        name=root_agent.name,
        description="Root coordinator for the Coverage Navigator screening assistant.",
        version="0.1.0",
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url="http://0.0.0.0:8000/a2a/app",
            )
        ],
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=True),
        skills=skills,
    )


async def _modify(card: AgentCard) -> AgentCard:
    """Run the card through the summariser.

    Args:
        card: The card to modify.

    Returns:
        The modified card.
    """
    return await _summarise_instruction_skills(_agent_descriptions(root_agent))(card)


def test_every_agent_has_a_description_to_publish() -> None:
    """The summary is only as good as the descriptions it substitutes in."""
    for agent in _agents(root_agent):
        assert agent.description.strip(), f"{agent.name} has no description"


@pytest.mark.asyncio
async def test_model_skill_loses_the_instruction() -> None:
    """A model skill is described by its agent, not by its prompt."""
    card = await _modify(
        _card(
            [
                _skill(
                    "coverage_navigator_coordinator",
                    ["llm"],
                    instructions.COORDINATOR_INSTRUCTION,
                )
            ]
        )
    )

    assert card.skills[0].description == root_agent.description


@pytest.mark.asyncio
async def test_sub_agent_skill_is_described_by_that_sub_agent() -> None:
    """The owner is read off the ``sub_agent:`` tag, not guessed from the id."""
    screener = next(
        a for a in _agents(root_agent) if a.name == "eligibility_screener_agent"
    )
    card = await _modify(
        _card(
            [
                _skill(
                    "eligibility_screener_agent_eligibility_screener_agent",
                    ["sub_agent:eligibility_screener_agent", "llm"],
                    instructions.SCREENER_INSTRUCTION,
                )
            ]
        )
    )

    assert card.skills[0].description == screener.description


@pytest.mark.asyncio
async def test_tool_skills_keep_their_docstring() -> None:
    """A tool docstring is written to be read by a caller. It stays."""
    docstring = "Search the benefit-program document corpus for passages."
    card = await _modify(
        _card(
            [
                _skill(
                    "program_researcher_agent_program_researcher_agent-search",
                    ["sub_agent:program_researcher_agent", "llm", "tools"],
                    docstring,
                )
            ]
        )
    )

    assert card.skills[0].description == docstring


@pytest.mark.asyncio
async def test_no_instruction_text_survives_on_any_skill() -> None:
    """The end-to-end property, over one skill per agent in the tree.

    Asserted on a distinctive line from each instruction rather than on length,
    because a truncated instruction would still be a disclosed instruction.
    """
    agents = _agents(root_agent)
    card = await _modify(
        _card(
            [
                _skill(f"{agent.name}_skill", ["sub_agent:" + agent.name, "llm"], text)
                for agent in agents
                if (text := getattr(agent, "instruction", "") or "")
            ]
        )
    )

    published = "\n".join(skill.description or "" for skill in card.skills)
    for marker in ("household_profile", "eligibility_findings", "sub_agent"):
        assert marker not in published
    for agent in agents:
        instruction = getattr(agent, "instruction", "") or ""
        for line in instruction.splitlines():
            if len(line.strip()) > 40:
                assert line.strip() not in published


@pytest.mark.asyncio
async def test_serving_the_card_repeatedly_returns_the_same_card() -> None:
    """The endpoint is a pure function of the card built at startup.

    The deployed card grew by one duplicate v0.3 interface per GET, because the
    compatibility step appended to the list on the shared object. Ten calls,
    because the failure is cumulative and a single repeat would also pass
    against a modifier that merely deduplicated the last one.
    """
    card = _card(
        [_skill("coverage_navigator_coordinator", ["llm"], "some instruction text")]
    )
    modify = _card_modifier(root_agent)

    served = [
        (await modify(card)).SerializeToString(deterministic=True) for _ in range(10)
    ]

    assert len(set(served)) == 1
    versions = [
        interface.protocol_version
        for interface in (await modify(card)).supported_interfaces or []
    ]
    assert versions.count("0.3") == 1


@pytest.mark.asyncio
async def test_the_startup_card_is_never_modified() -> None:
    """Serving the card leaves the object the request handler answers from alone.

    The same ``AgentCard`` instance is passed to ``DefaultRequestHandler``, so
    an in-place edit here is not only an ever-growing response -- it changes
    what the JSON-RPC side believes about itself.
    """
    card = _card(
        [_skill("coverage_navigator_coordinator", ["llm"], "some instruction text")]
    )
    before = card.SerializeToString(deterministic=True)

    await _card_modifier(root_agent)(card)

    assert card.SerializeToString(deterministic=True) == before
