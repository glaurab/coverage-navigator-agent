"""Shared fixtures for the unit tests.

The tools are tested against a *real* ``ToolContext`` rather than a stand-in.
State in ADK is a layered ``State`` object with a delta, and confirmation
requests write into ``EventActions``; a hand-rolled dict double would hide
mistakes in exactly the places these tools touch.
"""

from __future__ import annotations

import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import EventActions
from google.adk.sessions import InMemorySessionService, Session
from google.adk.tools import ToolContext


@pytest.fixture
def tool_context() -> ToolContext:
    """A ToolContext wired to an in-memory session, as a tool would receive it."""
    session_service = InMemorySessionService()
    session = Session(
        id="test-session",
        app_name="coverage-navigator-agent",
        user_id="test-user",
    )
    invocation_context = InvocationContext(
        session_service=session_service,
        invocation_id="test-invocation",
        agent=LlmAgent(name="test_agent", model="gemini-3.6-flash"),
        session=session,
    )
    return ToolContext(
        invocation_context,
        event_actions=EventActions(),
        function_call_id="test-function-call-id",
    )
