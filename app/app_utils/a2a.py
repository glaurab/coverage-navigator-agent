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

"""Attach A2A (Agent2Agent) endpoints to the FastAPI app.

func:`attach_a2a_routes` registers the dynamic
agent-card endpoint and the JSON-RPC endpoint so the same app serves A2A
alongside the adk_api routes, reachable by A2A clients and Gemini Enterprise A2A
registration.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import TYPE_CHECKING

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.routes.common import DefaultServerCallContextBuilder
from a2a.server.tasks import TaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentExtension, AgentInterface
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.utils.agent_card_builder import AgentCardBuilder


class _A2AServerCallContextBuilder(DefaultServerCallContextBuilder):
    """Context builder that ensures A2A-Version defaults correctly when missing.

    Proxy infrastructure (e.g. Google Cloud API Gateways) can strip custom HTTP headers
    like 'A2A-Version'. This builder attempts to infer A2A-version from the method name
    when the header is missing.
    """

    def build(self, request):
        context = super().build(request)
        headers = context.state.setdefault("headers", {})
        existing_version = (
            headers.get("A2A-Version")
            or headers.get("a2a-version")
            or headers.get("x-a2a-version")
            or headers.get("X-A2A-Version")
        )
        if existing_version:
            headers["A2A-Version"] = existing_version
            return context

        # 0.3 uses method names that include a '/' like "message/send"
        # 1.0 uses PascalCase like "SendMessage"
        json_body = getattr(request, "_json", {}) or {}
        method = json_body.get("method") if isinstance(json_body, dict) else None

        if method and "/" in str(method):
            headers["A2A-Version"] = "0.3"
        else:
            headers["A2A-Version"] = "1.0"

        return context


if TYPE_CHECKING:
    from fastapi import FastAPI
    from google.adk.agents import BaseAgent
    from google.adk.runners import Runner

# URI advertised on the agent card describing the executor extension shipped
# by ADK. Kept as a module-level constant so callers can override or extend
# the capabilities list when needed.
_ADK_AGENT_EXECUTOR_EXTENSION_URI = (
    "https://google.github.io/adk-docs/a2a/a2a-extension/"
)


def _agent_descriptions(agent: BaseAgent) -> dict[str, str]:
    """Map every agent in the tree to its one-line public description.

    Args:
        agent: The root agent.

    Returns:
        Agent name to description, for the whole tree.
    """
    found = {agent.name: (agent.description or "").strip()}
    for sub_agent in getattr(agent, "sub_agents", None) or []:
        found.update(_agent_descriptions(sub_agent))
    return found


def _summarise_instruction_skills(
    descriptions: dict[str, str],
) -> Callable[[AgentCard], Awaitable[AgentCard]]:
    """Build a card modifier that keeps the instructions off the agent card.

    ``AgentCardBuilder`` describes each agent's model skill with that agent's
    *instruction*, verbatim. For a scaffolded agent that is a sentence. For this
    one it is the coordinator's routing table, the session state keys, the names
    of every sub-agent and the numbered constitution -- roughly nineteen
    thousand characters of internals, published at a well-known URL to anyone
    entitled to read the card, which for an A2A agent is the point of having
    one. Constitution rule 10 keeps that material out of what the agent says;
    leaving it on the card would make the rule theatre.

    It is also the part of the system worth most to somebody attacking it. The
    routing table names the agent that owns submission and states the condition
    that reaches it.

    The tool skills are left exactly as they are. A tool docstring is a
    description of a capability, written to be read by another agent deciding
    whether to call it -- which is what a skill description is for.

    Args:
        descriptions: Agent name to public description, from
            :func:`_agent_descriptions`.

    Returns:
        A card modifier that replaces instruction-derived skill descriptions.
    """

    async def modifier(card: AgentCard) -> AgentCard:
        for skill in card.skills or []:
            tags = skill.tags or []
            if "tools" in tags:
                continue
            owner = next(
                (tag.split(":", 1)[1] for tag in tags if tag.startswith("sub_agent:")),
                card.name,
            )
            skill.description = descriptions.get(owner) or card.description
        return card

    return modifier


_V0_3_PROTOCOL_VERSION = "0.3"


async def _add_v0_3_compat_interface(card: AgentCard) -> AgentCard:
    """Advertise a v0.3 JSON-RPC interface so the served card stays consumable by
    v0.3 A2A clients — notably Gemini Enterprise registration, whose validator
    still requires the 0.3 card shape (top-level ``url``/``protocolVersion``).

    Idempotent: appends only if no 0.3 interface is advertised yet. It is called
    once per request on a card that may already carry one, and appending
    unconditionally grows the card by an interface per GET -- see
    :func:`_card_modifier` for how that came to happen and what stops it now.
    """
    interfaces = card.supported_interfaces
    if not interfaces:
        return card
    if any(
        interface.protocol_version == _V0_3_PROTOCOL_VERSION for interface in interfaces
    ):
        return card
    interfaces.append(
        AgentInterface(
            protocol_binding="JSONRPC",
            protocol_version=_V0_3_PROTOCOL_VERSION,
            url=interfaces[0].url,
        )
    )
    return card


def _card_modifier(agent: BaseAgent) -> Callable[[AgentCard], Awaitable[AgentCard]]:
    """Build the modifier applied to the card on every request for it.

    ``create_agent_card_routes`` hands the modifier *the* card object -- the one
    built at startup and kept for the lifetime of the process -- and serialises
    whatever comes back. A modifier that edits it in place therefore edits every
    later response too. The v0.3 compatibility step used to do exactly that, so
    the served card grew by one duplicate interface per GET: the first deploy's
    card was fetched a handful of times and came back advertising the same 0.3
    endpoint six times over, and nothing bounds that. Copying here is what makes
    the endpoint a pure function of the startup card; the idempotence guard in
    :func:`_add_v0_3_compat_interface` is the belt to this braces.

    Args:
        agent: The root agent, for the descriptions substituted onto the skills.

    Returns:
        An async card modifier: summarise the skills, then add the v0.3
        interface, both on a copy.
    """
    summarise = _summarise_instruction_skills(_agent_descriptions(agent))

    async def modifier(card: AgentCard) -> AgentCard:
        # copy.deepcopy, not model_copy: AgentCard is a protobuf message here,
        # not a pydantic model. It implements __deepcopy__.
        return await _add_v0_3_compat_interface(await summarise(deepcopy(card)))

    return modifier


def _default_capabilities() -> AgentCapabilities:
    """Returns the default A2A capabilities used by scaffolded projects."""
    return AgentCapabilities(
        streaming=True,
        extensions=[
            AgentExtension(
                uri=_ADK_AGENT_EXECUTOR_EXTENSION_URI,
                description=("Ability to use the new agent executor implementation"),
            ),
        ],
    )


def _resolve_app_url(app_url: str | None) -> str:
    """Resolve the public base URL advertised inside the agent card.

    Falls back in order: explicit ``app_url``, the ``APP_URL`` env var, the
    Agent Runtime ``/api`` passthrough self-built from runtime env vars (valid
    on the first deploy, before the CLI knows the server-assigned engine ID),
    then a local default.
    """
    if app_url:
        return app_url
    if env_url := os.getenv("APP_URL"):
        return env_url

    agent_engine_id = os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ID")
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    # Not GOOGLE_CLOUD_LOCATION: the agent pins it to "global", which would build
    # an invalid "global-aiplatform.googleapis.com" URL.
    location = os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION", "us-central1")
    if agent_engine_id and project and location:
        return (
            f"https://{location}-aiplatform.googleapis.com/reasoningEngines/v1"
            f"/projects/{project}/locations/{location}"
            f"/reasoningEngines/{agent_engine_id}/api"
        )

    return "http://0.0.0.0:8000"


async def attach_a2a_routes(
    app: FastAPI,
    *,
    agent: BaseAgent,
    runner: Runner,
    task_store: TaskStore,
    rpc_path: str,
    capabilities: AgentCapabilities | None = None,
    agent_version: str | None = None,
    app_url: str | None = None,
) -> None:
    """Register A2A routes (JSON-RPC + agent-card endpoints) under ``rpc_path``.

    Builds a dynamic agent card from ``agent`` and mounts the routes on ``app``.
    The ``runner`` should share the session/artifact/memory services with the
    standard ADK path. ``capabilities``, ``agent_version``, and ``app_url``
    override their defaults (streaming + ADK extension, ``AGENT_VERSION``,
    ``APP_URL``). Call once per app — typically in a FastAPI ``lifespan``, since
    the card is built asynchronously; repeated calls register duplicate routes.
    """
    resolved_app_url = _resolve_app_url(app_url)
    resolved_agent_version = agent_version or os.getenv("AGENT_VERSION", "0.1.0")
    resolved_capabilities = capabilities or _default_capabilities()

    agent_card = await AgentCardBuilder(
        agent=agent,
        capabilities=resolved_capabilities,
        rpc_url=f"{resolved_app_url}{rpc_path}",
        agent_version=resolved_agent_version,
    ).build()

    request_handler = DefaultRequestHandler(
        agent_executor=A2aAgentExecutor(runner=runner),
        task_store=task_store,
        agent_card=agent_card,
    )

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(
            agent_card,
            card_modifier=_card_modifier(agent),
            card_url=f"{rpc_path}{AGENT_CARD_WELL_KNOWN_PATH}",
        ),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler,
            rpc_url=rpc_path,
            context_builder=_A2AServerCallContextBuilder(),
            enable_v0_3_compat=True,
        ),
    )
