"""Agent wiring: who exists, what each one can reach, and how control moves.

Nothing in this file decides anything. Rules live in ``app/data``, behaviour in
``app/tools``, prose in ``app/config/instructions``, model choice in
``app/config/models``. What is left here is topology, which is the part worth
being able to read in one screen.

The shape is a coordinator with four routes off it. Three are single
specialists; the fourth is a sequential pipeline that ends in a
generator--critic loop. Two decisions in that topology are deliberate and worth
stating, because both look like mistakes otherwise:

*The drafter sits inside the review loop, not before it.* A loop containing only
a critic can find a problem on iteration one and then has nothing to do but find
the same problem again on iterations two and three. Putting the drafter in the
loop is what makes the critique actionable: critique, redraft, re-critique,
exit. The cost is that the first draft happens one level deeper than the agent
roster in the spec suggested; the benefit is that the loop can actually converge.

*Specialists cannot transfer to each other.* ``disallow_transfer_to_peers``
forces every route through the coordinator. Peer transfer would let intake jump
straight to submission, which is exactly the path that ends with an application
sent for a household nobody screened. One agent owning routing also means one
place to read when routing goes wrong.
"""

from __future__ import annotations

import logging
import os

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.apps import App
from google.adk.apps._configs import EventsCompactionConfig
from google.adk.apps.app import ResumabilityConfig
from google.adk.plugins import BasePlugin
from google.adk.plugins.bigquery_agent_analytics_plugin import (
    BigQueryAgentAnalyticsPlugin,
    BigQueryLoggerConfig,
)
from google.adk.plugins.global_instruction_plugin import GlobalInstructionPlugin
from google.adk.tools import exit_loop
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.cloud import bigquery

from app.config import instructions
from app.config.models import (
    CONVERSATION_MODEL,
    EXTRACTION_MODEL,
    REASONING_MODEL,
    gemini,
)
from app.memory.compaction import (
    COMPACTION_EVENT_RETENTION,
    COMPACTION_INTERVAL,
    COMPACTION_OVERLAP,
    COMPACTION_PROMPT,
    COMPACTION_TOKEN_THRESHOLD,
    MeasuredSummarizer,
)
from app.memory.writer import remember_turn
from app.observability import IntentOutcomePlugin
from app.reliability import ReflectAndRetryOnSilencePlugin
from app.safety import (
    ConstitutionJudgePlugin,
    ModelArmorPlugin,
    PiiArgumentPlugin,
)
from app.tools import (
    CHECKLIST_TOOLS,
    DRAFTING_TOOLS,
    HANDOFF_TOOLS,
    INTAKE_TOOLS,
    RESEARCH_TOOLS,
    REVIEW_TOOLS,
    SCREENING_TOOLS,
    SUBMISSION_TOOLS,
)

logger = logging.getLogger(__name__)

MAX_REVIEW_ITERATIONS = 3
"""Three passes at a draft. A critic that has not converged by the third pass is
disagreeing with the data, not with the draft, and looping further just spends
tokens telling the user nothing new."""

USER_FACING_AGENTS = frozenset(
    {
        "coverage_navigator_coordinator",
        "household_intake_agent",
        "eligibility_screener_agent",
        "program_researcher_agent",
        "submission_agent",
    }
)
"""The agents whose text a person actually reads.

Everything not named here is the package pipeline: the checklist builder, the
drafter and the critic produce artefacts rather than conversation, and the two
workflow agents around them produce no model text at all. The constitutional
judge is
scoped to this set because a judge that "corrected" the drafter's field values
or the critic's critique would have silently altered the package the person is
about to be shown to approve. Kept here rather than in ``app/safety`` because
this file is where the tree is defined and the two must not drift; the
integration tests assert they have not."""

MEMORY_RECALL_ENABLED = os.environ.get("CNAV_MEMORY", "on").lower() != "off"
"""Whether the agent recalls anything about a returning person.

On in production: that is the point of Memory Bank, and recall is scoped per
user id, so what comes back belongs to the person asking.

Off for ``agents-cli eval``, because the eval harness runs every case as the
same person. ``cmd_generate.py`` opens a fresh session per case but hard-codes
``user_id="eval-cli-user"``, and the server the run boots keeps one in-process
memory service alive across all of them, so case twenty recalls case nineteen's
household. Not a hypothesis: a golden case whose prompt described no household
at all was screened, drafted and costed for a family of four in San Mateo left
over from the case before, and all three metrics scored that turn well -- because
it *was* a good turn, for somebody else's household.

Twenty-two personas sharing one user id is an artefact of the harness, not a bug
in recall, but an eval whose cases are not independent measures nothing. So
recall is off there, and the two halves of the memory path are covered
elsewhere: the write in ``tests/unit/test_memory_writer.py``, the recall wiring
in ``tests/integration/test_agent.py``.
"""


def _recall_tools() -> list[BaseTool]:
    """``PreloadMemoryTool`` if recall is on, nothing if it is not.

    A list rather than a conditional at each call site, so the two agents that
    recall cannot drift apart: turning recall off for one and not the other
    would leave the coordinator greeting a person by a history intake is about
    to ask them for again.
    """
    return [PreloadMemoryTool()] if MEMORY_RECALL_ENABLED else []


# ---------------------------------------------------------------------------
# Specialists
# ---------------------------------------------------------------------------

household_intake_agent = LlmAgent(
    name="household_intake_agent",
    model=gemini(CONVERSATION_MODEL),
    description=(
        "Runs the plain-language intake conversation and records the household "
        "profile and income details. Use when either record is missing."
    ),
    instruction=instructions.INTAKE_INSTRUCTION,
    # PreloadMemoryTool is not a tool the model calls -- it has no declaration.
    # It runs before every request and prepends whatever Memory Bank holds for
    # this person to the instruction. Intake is where that pays: someone who
    # already said they read Spanish, live in Fresno County and finished a
    # screening in March should not be asked all three again in November.
    tools=[*INTAKE_TOOLS, *_recall_tools()],
    disallow_transfer_to_peers=True,
)

eligibility_screener_agent = LlmAgent(
    name="eligibility_screener_agent",
    model=gemini(REASONING_MODEL),
    description=(
        "Screens a recorded household against Medi-Cal, Covered California "
        "premium subsidies and hospital charity care, and explains the results. "
        "Use once the profile and income are recorded."
    ),
    instruction=instructions.SCREENER_INSTRUCTION,
    tools=list(SCREENING_TOOLS),
    disallow_transfer_to_peers=True,
)

program_researcher_agent = LlmAgent(
    name="program_researcher_agent",
    model=gemini(CONVERSATION_MODEL),
    description=(
        "Answers questions about how a specific program works -- coverage, "
        "rules, deadlines, how to apply -- from cited sources."
    ),
    instruction=instructions.RESEARCHER_INSTRUCTION,
    tools=list(RESEARCH_TOOLS),
    disallow_transfer_to_peers=True,
)

submission_agent = LlmAgent(
    name="submission_agent",
    model=gemini(CONVERSATION_MODEL),
    description=(
        "Presents the finished package, holds for explicit approval, submits to "
        "the navigator review queue, and owns handoffs to a human navigator."
    ),
    instruction=instructions.SUBMISSION_INSTRUCTION,
    tools=[*SUBMISSION_TOOLS, *HANDOFF_TOOLS],
    disallow_transfer_to_peers=True,
)


# ---------------------------------------------------------------------------
# Application package pipeline
# ---------------------------------------------------------------------------

document_checklist_builder = LlmAgent(
    name="document_checklist_builder",
    model=gemini(EXTRACTION_MODEL),
    description="Turns the eligible programs into the applicant's document checklist.",
    instruction=instructions.CHECKLIST_INSTRUCTION,
    tools=list(CHECKLIST_TOOLS),
)

application_form_drafter = LlmAgent(
    name="application_form_drafter",
    model=gemini(REASONING_MODEL),
    description="Maps the recorded household onto the program's form fields.",
    instruction=instructions.DRAFTER_INSTRUCTION,
    tools=list(DRAFTING_TOOLS),
)

application_quality_critic = LlmAgent(
    name="application_quality_critic",
    model=gemini(REASONING_MODEL),
    description="Adversarial completeness gate on the draft; exits the loop when ready.",
    instruction=instructions.CRITIC_INSTRUCTION,
    tools=[*REVIEW_TOOLS, exit_loop],
)

draft_review_loop = LoopAgent(
    name="draft_review_loop",
    description="Draft, critique, redraft until the package is complete.",
    max_iterations=MAX_REVIEW_ITERATIONS,
    sub_agents=[application_form_drafter, application_quality_critic],
)

# ADK 2.6 deprecates SequentialAgent in favour of the Workflow API, but its own
# deprecation warning says Workflow "cannot yet be used as an LlmAgent
# sub-agent". This pipeline hangs off an LlmAgent coordinator, so the deprecated
# class is the only one that works here. Revisit when that restriction lifts.
application_package_pipeline = SequentialAgent(
    name="application_package_pipeline",
    description=(
        "Builds the full application package: document checklist, then a "
        "drafted form reviewed until complete. Use when the user wants to apply."
    ),
    sub_agents=[document_checklist_builder, draft_review_loop],
)


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

root_agent = LlmAgent(
    name="coverage_navigator_coordinator",
    model=gemini(REASONING_MODEL),
    description="Root coordinator for the Coverage Navigator screening assistant.",
    instruction=instructions.COORDINATOR_INSTRUCTION,
    sub_agents=[
        household_intake_agent,
        eligibility_screener_agent,
        program_researcher_agent,
        application_package_pipeline,
        submission_agent,
    ],
    # Recall on the way in, so routing knows a returning person has already been
    # screened and does not send them back through intake.
    tools=_recall_tools(),
    # ...and the write on the way out. On the root rather than on each
    # specialist, so it fires once per invocation instead of once per agent the
    # turn happened to pass through. It queues and returns; see
    # app/memory/writer.py for why it must never await. Gated on the same flag
    # as recall: an eval run that wrote but did not read would still be filling
    # one shared user id with twenty-two strangers' households, and the next run
    # against a real memory service would read them back.
    after_agent_callback=remember_turn if MEMORY_RECALL_ENABLED else None,
)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def _analytics_plugins() -> list[BasePlugin]:
    """Build the BigQuery analytics plugin, or none if the project is unset.

    Returns:
        A list holding the plugin, empty when analytics cannot be configured.
    """
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        return []

    dataset_id = os.environ.get("BQ_ANALYTICS_DATASET_ID", "adk_agent_analytics")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    try:
        bigquery.Client(project=project_id).create_dataset(
            f"{project_id}.{dataset_id}", exists_ok=True
        )
        return [
            BigQueryAgentAnalyticsPlugin(
                project_id=project_id,
                dataset_id=dataset_id,
                location=location,
                config=BigQueryLoggerConfig(
                    gcs_bucket_name=os.environ.get("BQ_ANALYTICS_GCS_BUCKET"),
                    connection_id=os.environ.get("BQ_ANALYTICS_CONNECTION_ID"),
                ),
            )
        ]
    except Exception:
        # Telemetry is not worth an outage: an agent that refuses to start
        # because it could not create a BigQuery dataset helps nobody.
        logger.exception("BigQuery analytics disabled; continuing without it")
        return []


MAX_MODEL_RETRIES = 3
"""Retries after a model turn that produced nothing usable.

Not defensive programming for a hypothetical. Eight identical "Hi!" turns
against the running server produced one ``MALFORMED_FUNCTION_CALL`` from the
coordinator: three events, none carrying text, and a user who said hello and got
silence. The coordinator's only function call is ``transfer_to_agent``, so there
is nothing to fix in a tool schema -- the model simply emits an unparsable call
now and then, and the fix has to live in the runtime.

``ReflectAndRetryModelPlugin`` feeds the failure back to the model as guidance
and re-asks. Three retries, raised from two by the golden eval: every run of the
suite lost a case or two to a malformed call that had already been retried, so
the per-attempt failure rate on a long screening turn is nothing like the one
measured on "Hi!". ``throw_exception_if_retry_exceeded`` stays off -- if every
attempt malforms, the caller gets ADK's error response, which the server turns
into a handled event, rather than a stack trace out of the streaming endpoint.

The same budget covers the second way a turn goes quiet, which the golden eval
found: a *successful* response carrying no parts at all. ADK treats that as an
error when it is not streaming and this agent always streams, so
:class:`~app.reliability.silence.ReflectAndRetryOnSilencePlugin` widens the
plugin's definition of a model error to include it. Both failures look identical
from the outside -- somebody asked for help and nothing came back.
"""

IS_RESUMABLE = os.environ.get("CNAV_RESUMABLE", "true").lower() != "false"
"""Whether the app checkpoints so a paused invocation can be resumed.

On in production, because the submission tool suspends the invocation on a
confirmation request and resumes when the user answers -- without checkpoints
that pause is a dead end and the human-in-the-loop gate does not work.

Off only for ``agents-cli eval``. Resumability makes ADK emit checkpoint events
that carry ``actions`` and no ``content``; ``agents-cli`` 1.4.0 treats any
content-less event as fatal (``_parse_sse_event`` in ``eval/cmd_generate.py``
raises "Malformed agent event: missing content"), so with it on, every eval case
fails before it is graded. Verified, not guessed: three cases, 0/3 with it on and
3/3 with it off, nothing else changed.

Turning it off for evals is sound because checkpoint events are invisible to the
model -- the prompt, tools and responses are identical either way, so the graded
transcript is the real one. What it does not cover is the pause-and-resume path
itself, which is why ``tests/integration/test_hitl_confirmation.py`` exercises
that against a resumable app instead.
"""

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[
        # The constitution is attached once, at App level, so it reaches every
        # agent in the tree from one definition -- there are no per-agent copies
        # to drift apart. LlmAgent.global_instruction did the same thing and is
        # deprecated in ADK 2.6 in favour of this plugin.
        GlobalInstructionPlugin(global_instruction=instructions.CONSTITUTION),
        # --- Safety, in the order it runs -------------------------------
        #
        # ADK's plugin manager stops at the first callback that returns a
        # value (``_run_callbacks`` in plugin_manager.py), so this list is a
        # precedence order and not a set. Three consequences were designed
        # for rather than discovered:
        #
        # 1. Armor before the judge. A response Model Armor replaces is
        #    already a fixed safe string; sending it to a judge would spend a
        #    model call asking whether this file's own text breaks this file's
        #    own rules.
        # 2. Both of them before the retry plugin. Neither one touches a
        #    content-less response, which is exactly the shape a malformed
        #    function call arrives in, so they pass those straight through to
        #    ReflectAndRetry -- while the reverse order would let every
        #    response that plugin returns skip screening entirely.
        # 3. Redaction before analytics. BigQuery logging is a tool-call
        #    observer; if it ran first it would have written the identifier to
        #    a table before the redactor ever saw the argument. The same
        #    applies to IntentOutcomePlugin, which logs the arguments it sees:
        #    both observers sit behind the redactor, and neither is upstream of
        #    it by accident.
        ModelArmorPlugin(),
        ConstitutionJudgePlugin(judged_agents=USER_FACING_AGENTS),
        # Recovers the turns that would otherwise reach the person as silence:
        # a malformed function call, and -- the eval's contribution -- a
        # successful response with nothing in it. See MAX_MODEL_RETRIES and
        # app/reliability/silence.py.
        # There is a sibling ReflectAndRetryToolPlugin, deliberately not used:
        # @guided_tool already turns every tool failure into a result envelope
        # carrying remediation the model can act on, so no tool call in this
        # system raises for a retry plugin to catch.
        ReflectAndRetryOnSilencePlugin(
            max_retries=MAX_MODEL_RETRIES,
            throw_exception_if_retry_exceeded=False,
        ),
        PiiArgumentPlugin(),
        # --- Observability, behind the redactor -------------------------
        IntentOutcomePlugin(),
        *_analytics_plugins(),
    ],
    resumability_config=ResumabilityConfig(is_resumable=IS_RESUMABLE),
    # In-session compaction. Both triggers are configured because they catch
    # different conversations: the sliding window catches the long chatty
    # intake that never gets token-heavy, the token threshold catches the short
    # one that pasted in a benefits letter. Rationale for each number is in
    # app/memory/compaction.py.
    events_compaction_config=EventsCompactionConfig(
        summarizer=MeasuredSummarizer(
            llm=gemini(CONVERSATION_MODEL),
            prompt_template=COMPACTION_PROMPT,
        ),
        compaction_interval=COMPACTION_INTERVAL,
        overlap_size=COMPACTION_OVERLAP,
        token_threshold=COMPACTION_TOKEN_THRESHOLD,
        event_retention_size=COMPACTION_EVENT_RETENTION,
    ),
)
