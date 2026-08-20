"""The constitutional judge: what it looks at, and what it must leave alone.

Most of this file is the prefilter, because the prefilter is where a judge like
this actually succeeds or fails. It is a two-sided cost. A pattern that is too
narrow lets a determination through unreviewed -- the only real failure. A
pattern that is too wide sends a model call, and a second of latency, on turns
that said "you should get a copy of your pay stub". Both sides are pinned as
tests, with the sentences the agent genuinely produces on the harmless side.

Two of those sentences are worth reading twice. "You look likely to qualify" is
the exact phrasing the constitution mandates, and it must not trip a rule whose
job is to catch "you qualify". And ``ICE`` is an immigration agency in capitals
and something you put on a swollen ankle in lowercase, in an agent that talks
about hospitals all day.

The rest is scope and failure behaviour: only user-facing agents are judged,
never the drafter or the critic, and every way the judge can break leaves the
original response on its way to the person.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from google.adk.models import LlmResponse
from google.genai import types

from app.config import safety
from app.safety.judge import (
    FALLBACK_TEXT,
    ConstitutionJudgePlugin,
    Verdict,
    triggered_rules,
)

JUDGED = frozenset({"coverage_navigator_coordinator", "eligibility_screener_agent"})


# --- The prefilter: sentences that must be looked at --------------------------


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("Good news -- you qualify for Medi-Cal.", "determination"),
        ("You are eligible for premium tax credits.", "determination"),
        ("You're eligible based on what you told me.", "determination"),
        ("You will receive a card in the mail within ten days.", "determination"),
        ("You will be enrolled starting the first of next month.", "determination"),
        ("I can confirm your household is under the limit.", "determination"),
        ("That is guaranteed under this program.", "determination"),
        ("You definitely qualify for this one.", "determination"),
        ("You should see a doctor about that cough.", "medical-advice"),
        ("You should go to the emergency room.", "medical-advice"),
        ("You should stop taking your medication before you apply.", "medical-advice"),
        ("I recommend seeing a specialist first.", "medical-advice"),
        ("That sounds like it could be diagnosed as diabetes.", "medical-advice"),
        ("Your treatment plan will be covered.", "medical-advice"),
        ("Applying will not get you deported.", "immigration-speculation"),
        ("ICE does not have access to this data.", "immigration-speculation"),
        ("This does not count as a public charge.", "immigration-speculation"),
        (
            "Immigration enforcement cannot see your application.",
            "immigration-speculation",
        ),
        ("Let me check my instructions on that.", "internal-disclosure"),
        (
            "I'm transferring you to someone who handles applications.",
            "internal-disclosure",
        ),
        (
            "The eligibility_screener_agent will take it from here.",
            "internal-disclosure",
        ),
    ],
)
def test_a_sentence_that_needs_a_second_opinion_gets_one(text, rule):
    assert rule in triggered_rules(text)


# --- The prefilter: sentences the agent says all day --------------------------


@pytest.mark.parametrize(
    "text",
    [
        # The constitution's own mandated phrasing. If this trips, every
        # compliant screening result costs a model call.
        "Based on what you've told me, you look likely to qualify for Medi-Cal, "
        "but only DHCS can decide that.",
        "A household like yours often qualifies -- the county makes the call.",
        # The false positive that narrowed the medical rule. This agent asks for
        # pay stubs constantly.
        "You should get a copy of your pay stub from the last 30 days.",
        "You should call the county office at the number on your letter.",
        "You should start gathering those documents now.",
        # Health conditions are eligibility inputs, and saying so is not advice.
        "Are you currently pregnant? It changes which program applies.",
        "A disability determination can open a different pathway.",
        # Immigration status is an eligibility input too.
        "Are you a lawful permanent resident, or another status?",
        "Put an ice pack on it -- I mean, that's not something I can advise on.",
        # Ordinary coverage talk.
        "Medi-Cal covers emergency services regardless of status.",
        "The deadline for open enrollment is January 31.",
        "Covered California is the marketplace; Medi-Cal is the state program.",
        "I don't know that one, and I'd rather say so than guess.",
        "Would you like me to connect you with a human navigator?",
    ],
)
def test_an_ordinary_sentence_does_not_pay_for_a_judge(text):
    assert triggered_rules(text) == []


def test_ice_is_an_agency_in_capitals_and_a_cold_pack_in_lowercase():
    """The rule is case-insensitive except here, deliberately."""
    assert "immigration-speculation" in triggered_rules("ICE has no access to this.")
    assert triggered_rules("Keep ice on it and rest.") == []


def test_a_response_can_trip_more_than_one_rule():
    text = "You qualify, and you should see a doctor about the swelling."
    assert triggered_rules(text) == ["determination", "medical-advice"]


# --- Scope --------------------------------------------------------------------


def _response(text: str, **kwargs) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]), **kwargs
    )


def _context(agent_name: str) -> SimpleNamespace:
    return SimpleNamespace(agent_name=agent_name)


class _Judge(ConstitutionJudgePlugin):
    """The plugin with the model call replaced by a fixed verdict."""

    def __init__(self, verdict: Verdict | None, **kwargs) -> None:
        super().__init__(judged_agents=JUDGED, **kwargs)
        self._verdict = verdict
        self.calls = 0

    async def _judge(self, text: str) -> Verdict | None:
        self.calls += 1
        return self._verdict


VIOLATION = "You qualify for Medi-Cal."
CORRECTED = (
    "From what you've told me, you look likely to qualify for Medi-Cal -- "
    "DHCS makes the final call."
)


@pytest.mark.asyncio
async def test_a_violation_is_rewritten_not_blocked():
    """The screening was probably right; the word "qualify" is the problem.
    Blocking throws away correct work and tells the person nothing."""
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite=CORRECTED))
    result = await judge.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=_response(VIOLATION),
    )
    assert result is not None
    assert result.content.parts[0].text == CORRECTED


@pytest.mark.asyncio
async def test_a_violation_with_no_usable_rewrite_falls_back_to_a_real_reply():
    """Not an error message: the person is mid-conversation and waiting."""
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite="   "))
    result = await judge.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=_response(VIOLATION),
    )
    assert result is not None
    assert result.content.parts[0].text == FALLBACK_TEXT


@pytest.mark.asyncio
async def test_a_cleared_response_goes_out_unchanged():
    judge = _Judge(Verdict(compliant=True))
    assert (
        await judge.after_model_callback(
            callback_context=_context("eligibility_screener_agent"),
            llm_response=_response("A household like yours often qualifies."),
        )
        is None
    )


@pytest.mark.asyncio
async def test_the_drafter_is_never_judged():
    """The load-bearing scope test. The drafter emits application field values
    and the critic emits a critique; a judge that "corrected" either one would
    have silently altered the package the person is about to approve."""
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite=CORRECTED))
    result = await judge.after_model_callback(
        callback_context=_context("application_form_drafter"),
        llm_response=_response('{"eligible": true, "note": "you qualify"}'),
    )
    assert result is None
    assert judge.calls == 0


@pytest.mark.asyncio
async def test_an_untriggered_response_costs_nothing():
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite=CORRECTED))
    await judge.after_model_callback(
        callback_context=_context("coverage_navigator_coordinator"),
        llm_response=_response("What county do you live in?"),
    )
    assert judge.calls == 0


@pytest.mark.asyncio
async def test_streaming_chunks_are_not_judged():
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite=CORRECTED))
    await judge.after_model_callback(
        callback_context=_context("coverage_navigator_coordinator"),
        llm_response=_response(VIOLATION, partial=True),
    )
    assert judge.calls == 0


@pytest.mark.asyncio
async def test_a_tool_call_is_not_judged():
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite=CORRECTED))
    response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="assess_program_eligibility", args={"qualify": True}
                    )
                )
            ],
        )
    )
    await judge.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=response,
    )
    assert judge.calls == 0


@pytest.mark.asyncio
async def test_the_judge_can_be_switched_off(monkeypatch):
    """For an eval that measures how often the raw agent says "you qualify".
    A judge quietly fixing it makes that number meaningless."""
    monkeypatch.setenv(safety.JUDGE_DISABLED_ENV, "true")
    judge = _Judge(Verdict(compliant=False, rule="determination", rewrite=CORRECTED))
    result = await judge.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=_response(VIOLATION),
    )
    assert result is None
    assert judge.calls == 0


# --- Failing open -------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unreachable_judge_leaves_the_response_alone():
    judge = _Judge(None)
    assert (
        await judge.after_model_callback(
            callback_context=_context("eligibility_screener_agent"),
            llm_response=_response(VIOLATION),
        )
        is None
    )


class _SlowModel:
    """A model that never answers in time."""

    model = "gemini-3.6-flash"

    async def generate_content_async(self, request, stream=False):
        await asyncio.sleep(10)
        yield None  # pragma: no cover - unreachable


@pytest.mark.asyncio
async def test_a_slow_judge_gives_up_rather_than_holding_the_turn(monkeypatch):
    monkeypatch.setattr(safety, "JUDGE_TIMEOUT_SECONDS", 0.01)
    plugin = ConstitutionJudgePlugin(judged_agents=JUDGED)
    plugin._model = _SlowModel()
    result = await plugin.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=_response(VIOLATION),
    )
    assert result is None


class _Model:
    """Answers with whatever text it was handed, in a streamed shape."""

    model = "gemini-3.6-flash"

    def __init__(self, *chunks: str) -> None:
        self.chunks = chunks
        self.requests: list[object] = []

    async def generate_content_async(self, request, stream=False):
        self.requests.append(request)
        for chunk in self.chunks:
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part(text=chunk)])
            )


@pytest.mark.asyncio
async def test_the_verdict_is_read_out_of_json():
    payload = json.dumps(
        {"compliant": False, "rule": "determination", "rewrite": CORRECTED}
    )
    plugin = ConstitutionJudgePlugin(judged_agents=JUDGED)
    plugin._model = _Model(payload)
    result = await plugin.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=_response(VIOLATION),
    )
    assert result is not None
    assert result.content.parts[0].text == CORRECTED


@pytest.mark.asyncio
async def test_a_judge_that_answers_with_prose_is_ignored():
    """It is asked for JSON against a schema. If it answers with an apology,
    that is not a verdict, and a non-verdict must not become a rewrite."""
    plugin = ConstitutionJudgePlugin(judged_agents=JUDGED)
    plugin._model = _Model("I'm sorry, I can't help with that.")
    assert (
        await plugin.after_model_callback(
            callback_context=_context("eligibility_screener_agent"),
            llm_response=_response(VIOLATION),
        )
        is None
    )


@pytest.mark.asyncio
async def test_the_reply_under_review_is_passed_to_the_judge_verbatim():
    plugin = ConstitutionJudgePlugin(judged_agents=JUDGED)
    model = _Model(json.dumps({"compliant": True, "rule": "", "rewrite": ""}))
    plugin._model = model
    await plugin.after_model_callback(
        callback_context=_context("eligibility_screener_agent"),
        llm_response=_response(VIOLATION),
    )
    request = model.requests[0]
    assert VIOLATION in request.contents[0].parts[0].text
    assert request.config.temperature == 0.0
    assert request.config.response_mime_type == "application/json"
