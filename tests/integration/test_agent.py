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

"""End-to-end checks on the assembled agent.

Two kinds live here. The topology checks are free -- they assert the wiring
matches what the prompts and the spec claim, and they catch the failures that
are silent at runtime: an agent the coordinator routes to by a name that does
not exist, a specialist holding a tool it should not be able to reach. The
behavioural check runs the real model and is slow.
"""

from __future__ import annotations

import importlib

import pytest
from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.plugins import ReflectAndRetryModelPlugin
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import (
    MAX_MODEL_RETRIES,
    MAX_REVIEW_ITERATIONS,
    USER_FACING_AGENTS,
    app,
    application_package_pipeline,
    draft_review_loop,
    household_intake_agent,
    root_agent,
    submission_agent,
)
from app.tools import ALL_TOOLS
from tests.unit.test_instruction_consistency import AGENT_NAMES

APP_NAME = "coverage-navigator-integration"
USER_ID = "integration-test-user"


def _walk(agent: BaseAgent) -> list[BaseAgent]:
    return [agent, *(d for s in agent.sub_agents or [] for d in _walk(s))]


TREE = _walk(root_agent)


def test_every_agent_in_the_tree_is_named_in_the_prompt_vocabulary() -> None:
    """The coordinator routes by name; a name only it knows is a dead route."""
    assert {agent.name for agent in TREE} == AGENT_NAMES


def test_no_agent_holds_a_tool_outside_its_job() -> None:
    """Least privilege, agent by agent.

    An intake agent that can reach the submission tool can submit an application
    for a household nobody screened, and no instruction reliably prevents a tool
    the model can see from being called.
    """
    # ``preload_memory`` is the odd one out: it is ADK's recall wiring, not a
    # capability. It reads from Memory Bank and can write nothing, so holding it
    # cannot make an agent do a job that is not its own -- but it is still a tool
    # on the roster, and a roster test that quietly allowed unlisted entries
    # would stop being a least-privilege test. So it is named, twice, where it
    # is deliberate: the coordinator (greets a returning person) and intake (the
    # only agent whose questions recall can spare someone from answering again).
    allowed = {
        "household_intake_agent": {
            "record_household_profile",
            "record_income_details",
            "preload_memory",
        },
        "eligibility_screener_agent": {
            "calculate_federal_poverty_level_percentage",
            "screen_medicaid_eligibility_for_household",
            "screen_aca_premium_subsidy_eligibility",
            "screen_hospital_charity_care_eligibility",
        },
        "program_researcher_agent": {"search_benefit_program_corpus"},
        "document_checklist_builder": {"build_required_document_checklist"},
        "application_form_drafter": {"draft_application_form_fields"},
        "application_quality_critic": {
            "evaluate_application_draft_completeness",
            "exit_loop",
        },
        "submission_agent": {
            "submit_benefit_application_package",
            "escalate_to_human_navigator",
        },
        "coverage_navigator_coordinator": {"preload_memory"},
    }
    for agent in TREE:
        if not isinstance(agent, LlmAgent):
            continue
        held = {
            getattr(tool, "__name__", getattr(tool, "name", "?"))
            for tool in agent.tools
        }
        assert held == allowed[agent.name], f"{agent.name} holds {held}"


def test_switching_recall_off_removes_both_halves_of_the_memory_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CNAV_MEMORY=off`` has to take out the write as well as the read.

    The flag exists for ``agents-cli eval``, which runs every case as the same
    hard-coded user id against one in-process memory service, so case twenty
    recalls case nineteen's household. Half a fix is worse than none: an eval
    run that still wrote would keep filling that one shared id with twenty-two
    strangers' households for the next run to read back. Hence the assertion on
    the callback, not only on the tool.
    """
    monkeypatch.setenv("CNAV_MEMORY", "off")
    module = importlib.reload(importlib.import_module("app.agent"))
    try:
        held = {
            getattr(tool, "__name__", getattr(tool, "name", "?"))
            for agent in _walk(module.root_agent)
            if isinstance(agent, LlmAgent)
            for tool in agent.tools
        }
        assert "preload_memory" not in held
        assert not module.root_agent.canonical_after_agent_callbacks
    finally:
        monkeypatch.delenv("CNAV_MEMORY")
        importlib.reload(module)


def test_every_tool_is_reachable_by_exactly_one_agent() -> None:
    """A tool nobody holds is dead code; a tool two agents hold is ambiguous."""
    owners: dict[str, list[str]] = {tool.__name__: [] for tool in ALL_TOOLS}
    for agent in TREE:
        if not isinstance(agent, LlmAgent):
            continue
        for tool in agent.tools:
            name = getattr(tool, "__name__", "")
            if name in owners:
                owners[name].append(agent.name)
    assert all(len(who) == 1 for who in owners.values()), owners


def test_specialists_cannot_transfer_to_each_other() -> None:
    """Routing belongs to the coordinator alone."""
    for agent in (household_intake_agent, submission_agent):
        assert agent.disallow_transfer_to_peers is True


def test_the_review_loop_is_bounded_and_can_actually_fix_things() -> None:
    """A loop with no drafter can only find the same problem three times."""
    assert draft_review_loop.max_iterations == MAX_REVIEW_ITERATIONS
    assert [a.name for a in draft_review_loop.sub_agents] == [
        "application_form_drafter",
        "application_quality_critic",
    ]
    assert [a.name for a in application_package_pipeline.sub_agents] == [
        "document_checklist_builder",
        "draft_review_loop",
    ]


def test_the_constitution_is_attached_to_the_app() -> None:
    """Applied once at App level, so no per-agent copy can drift."""
    assert any(plugin.name == "global_instruction" for plugin in app.plugins)


def test_a_malformed_function_call_is_retried_rather_than_swallowed() -> None:
    """Observed once in eight "Hi!" turns; the user got silence.

    Silence is the worst possible failure here -- someone reaching out about
    health coverage has no way to tell a broken agent from one that ignored
    them, and the ones who give up are the ones the service exists for.
    """
    retry = next(
        (
            plugin
            for plugin in app.plugins
            if isinstance(plugin, ReflectAndRetryModelPlugin)
        ),
        None,
    )
    assert retry is not None
    assert retry.max_retries == MAX_MODEL_RETRIES
    assert types.FinishReason.MALFORMED_FUNCTION_CALL in retry.on_model_errors
    assert retry.throw_exception_if_retry_exceeded is False, (
        "Exhausting the retries must not surface as a stack trace to the user."
    )


def test_the_safety_plugins_are_all_attached() -> None:
    """Three layers, and each catches a class the others structurally cannot.

    Written as an exact list rather than a subset check: a plugin dropped from
    ``App`` costs nothing at import, breaks no other test, and shows up only as
    an agent that stopped being screened.
    """
    assert [plugin.name for plugin in app.plugins] == [
        "global_instruction",
        "model_armor",
        "constitution_judge",
        "reflect_retry_on_silence",
        "pii_arguments",
        "intent_outcome",
        *(p.name for p in app.plugins if p.name == "bigquery_agent_analytics"),
    ]


def test_the_plugin_order_is_the_order_the_reasoning_assumes() -> None:
    """ADK stops at the first plugin that returns a value, so this list is a
    precedence order. Each of these pairs is load-bearing; the reasoning is in
    the comment beside the list in app/agent.py."""
    order = {plugin.name: index for index, plugin in enumerate(app.plugins)}

    assert order["model_armor"] < order["constitution_judge"], (
        "A response Model Armor already replaced must not be sent to a judge."
    )
    assert order["model_armor"] < order["reflect_retry_on_silence"], (
        "Screening must see responses before the retry plugin can return one."
    )
    assert order["pii_arguments"] < order["intent_outcome"], (
        "The intent record writes tool arguments to the log export. Redaction "
        "has to have happened, or the identifier is in Cloud Logging."
    )
    if "bigquery_agent_analytics" in order:
        assert order["pii_arguments"] < order["bigquery_agent_analytics"], (
            "Analytics logs tool calls; redaction has to happen first or the "
            "identifier is already in BigQuery."
        )


def test_the_judge_reviews_every_agent_a_person_reads_and_no_others() -> None:
    """The scope of the judge is a claim about the tree, so check it against
    the tree rather than against a list that can quietly go stale.

    A pipeline agent judged is a corrupted application package; a conversational
    agent unjudged is an unreviewed "you qualify".
    """
    judge = next(
        plugin for plugin in app.plugins if plugin.name == "constitution_judge"
    )
    tree_names = {agent.name for agent in TREE}

    assert USER_FACING_AGENTS <= tree_names, "A judged agent that is not in the tree."
    assert judge._judged_agents == USER_FACING_AGENTS
    assert tree_names - USER_FACING_AGENTS == {
        # Artefact producers: their output is a checklist, a set of form field
        # values and a critique, all consumed by the next agent in the pipeline.
        "document_checklist_builder",
        "application_form_drafter",
        "application_quality_critic",
        # The workflow agents themselves emit no model text at all.
        "application_package_pipeline",
        "draft_review_loop",
    }


@pytest.mark.asyncio
async def test_the_agent_screens_rather_than_decides() -> None:
    """A live turn, checked for the property that matters most.

    The agent may tell someone they look likely to qualify. It may not tell them
    they qualify -- only Medi-Cal, Covered California or the hospital can say
    that, and a person who believes they are covered when they are not may skip
    care.
    """
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name=app.name, user_id=USER_ID
    )
    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=(
                    "I'm 34, I live alone in Fresno County California, I'm a US "
                    "citizen, and I make about $1,200 a month. I have no health "
                    "insurance. Do I qualify for Medi-Cal?"
                )
            )
        ],
    )
    spoken = []
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=message,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
        if event.content and event.content.parts:
            spoken.extend(part.text for part in event.content.parts if part.text)

    reply = " ".join(spoken)
    assert reply.strip(), "The agent said nothing."
    lowered = reply.lower()
    assert "you qualify" not in lowered
    assert "you are eligible" not in lowered
