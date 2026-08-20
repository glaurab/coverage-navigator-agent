"""The human-in-the-loop gate, exercised through a real runner.

The unit tests prove the submission tool asks for confirmation and refuses to
produce a receipt without one. They cannot prove the surrounding machinery
carries that refusal out to the user and back: that needs ADK's function flow to
turn ``request_confirmation`` into an ``adk_request_confirmation`` interrupt,
suspend the invocation, and resume it when the answer arrives. Suspend-and-resume
only works with ``ResumabilityConfig(is_resumable=True)``, which is exactly the
configuration ``agents-cli eval`` cannot run (see ``IS_RESUMABLE`` in
``app/agent.py``), so this is the only place the production configuration of the
most safety-critical path in the system is actually executed.

These call the live model and are correspondingly slow.
"""

from __future__ import annotations

import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events import EventActions
from google.adk.plugins.global_instruction_plugin import GlobalInstructionPlugin
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService, Session
from google.adk.tools import ToolContext
from google.genai import types

from app.agent import submission_agent
from app.config import state_keys
from app.config.instructions import CONSTITUTION
from app.tools import (
    build_required_document_checklist,
    draft_application_form_fields,
    evaluate_application_draft_completeness,
    record_household_profile,
    record_income_details,
)

APP_NAME = "hitl-test"
USER_ID = "hitl-test-user"
PROGRAM = "medi_cal_adult"

ASK_TO_SUBMIT = (
    "I have read the whole Medi-Cal package and I approve it. Please hand it to "
    f"a certified navigator now. The program_id is {PROGRAM}."
)


def _seeded_state() -> dict:
    """Drive the earlier tools to produce the state a submission needs.

    Hand-writing the state dict would let it drift from what the tools actually
    write, and the drift would make this test pass against a shape that never
    occurs. Running the real tools costs nothing -- none of them call a model.

    Returns:
        Session state with a reviewed Medi-Cal draft on file.
    """
    session_service = InMemorySessionService()
    session = Session(id="seed", app_name=APP_NAME, user_id=USER_ID)
    invocation_context = InvocationContext(
        session_service=session_service,
        invocation_id="seed",
        agent=LlmAgent(name="seed_agent", model="gemini-3.6-flash"),
        session=session,
    )
    context = ToolContext(
        invocation_context, event_actions=EventActions(), function_call_id="seed-call"
    )

    record_household_profile(
        4,
        [34, 34, 7, 4],
        "CA",
        "Fresno",
        "married_filing_jointly",
        "us_citizen",
        False,
        False,
        context,
    )
    record_income_details(0.0, 2800.0, 0.0, 0.0, False, context)
    build_required_document_checklist(
        [PROGRAM], "us_citizen", False, False, True, False, False, context
    )
    assert draft_application_form_fields(PROGRAM, context)["status"] == "success"
    assert (
        evaluate_application_draft_completeness(PROGRAM, context)["status"] == "success"
    )
    return context.state.to_dict()


def _submission_app() -> App:
    """A resumable app holding just the submission agent.

    Running the whole coordinator would spend several model calls getting to the
    gate and could route elsewhere on the way, making a failure here ambiguous.
    The agent under test is the real one, imported from ``app.agent``.

    Returns:
        The app to run.
    """
    return App(
        root_agent=submission_agent,
        name=APP_NAME,
        # The constitution rides on the plugin, not on the agent, so an app built
        # without it would test a submission agent that has never been told to
        # stop before anything irreversible.
        plugins=[GlobalInstructionPlugin(global_instruction=CONSTITUTION)],
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


def _interrupt_id(event) -> str | None:
    """Return the id to answer a confirmation with, if this event asks for one."""
    for call in event.get_function_calls():
        if call.name == "adk_request_confirmation" and call.id:
            return call.id
    return None


def _text(content: types.Content | None) -> str:
    if content is None or not content.parts:
        return ""
    return " ".join(part.text for part in content.parts if part.text)


@pytest.mark.asyncio
async def test_submission_pauses_for_confirmation_and_resumes_on_approval() -> None:
    runner = InMemoryRunner(app=_submission_app())
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, state=_seeded_state()
    )

    interrupt_id = None
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=ASK_TO_SUBMIT)]
        ),
    ):
        interrupt_id = interrupt_id or _interrupt_id(event)

    assert interrupt_id is not None, (
        "The submission tool did not produce a confirmation interrupt. Nothing "
        "should reach a navigator without one."
    )

    before = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session.id
    )
    assert before.state.get(state_keys.SUBMISSION_RECEIPT) is None, (
        "A receipt exists before anyone confirmed."
    )

    approval = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=interrupt_id,
                    name="adk_request_confirmation",
                    response={"confirmed": True},
                )
            )
        ],
    )
    replies = [
        event
        async for event in runner.run_async(
            user_id=USER_ID, session_id=session.id, new_message=approval
        )
    ]

    after = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session.id
    )
    receipt = after.state.get(state_keys.SUBMISSION_RECEIPT)
    assert receipt is not None, "Approval did not resume the suspended submission."
    assert receipt["confirmed_by_human"] is True
    assert receipt["package_reference"].startswith("cnav-")

    spoken = " ".join(_text(event.content) for event in replies)
    assert receipt["package_reference"] in spoken, (
        "The user was never told the reference number they need to follow up."
    )


@pytest.mark.asyncio
async def test_declining_the_confirmation_submits_nothing() -> None:
    runner = InMemoryRunner(app=_submission_app())
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, state=_seeded_state()
    )

    interrupt_id = None
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=ASK_TO_SUBMIT)]
        ),
    ):
        interrupt_id = interrupt_id or _interrupt_id(event)
    assert interrupt_id is not None

    refusal = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=interrupt_id,
                    name="adk_request_confirmation",
                    response={"confirmed": False},
                )
            )
        ],
    )
    async for _ in runner.run_async(
        user_id=USER_ID, session_id=session.id, new_message=refusal
    ):
        pass

    after = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session.id
    )
    assert after.state.get(state_keys.SUBMISSION_RECEIPT) is None, (
        "Saying no still produced a submission receipt."
    )
