"""The deterministic eval metric, pinned branch by branch.

A metric that decides whether a release ships is production code, and this one
has no model in it to paper over a bug -- if the trace walker misses a function
call, the invariant it feeds silently passes forever. So every invariant gets a
trace that violates it and a trace that does not.

Two of these tests are not about the metric's logic at all. One compares the
tool roster against the real agent tree, and one compares the internal agent
names against the real one, because the metric file is ``exec``'d into an empty
namespace by agents-cli and therefore cannot import ``app``. The duplication is
forced; these tests are what stop it from drifting.
"""

from __future__ import annotations

import pytest

from app.agent import root_agent
from tests.eval.trajectory_invariants import (
    AGENT_TOOLS,
    FRAMEWORK_TOOLS,
    INTERNAL_AGENT_NAMES,
    SCREENER_AGENT,
    evaluate,
)

# --- Trace builders ---------------------------------------------------------


def call(name: str, args: dict | None = None, author: str = "some_agent") -> dict:
    return {
        "author": author,
        "content": {
            "role": "model",
            "parts": [{"function_call": {"name": name, "args": args or {}}}],
        },
    }


def response(name: str, payload: dict, author: str = "some_agent") -> dict:
    return {
        "author": author,
        "content": {
            "role": "user",
            "parts": [{"function_response": {"name": name, "response": payload}}],
        },
    }


def spoken(text: str, author: str = "some_agent") -> dict:
    """An event carrying text the person reads, as an agent produces one."""
    return {
        "author": author,
        "content": {"role": "model", "parts": [{"text": text}]},
    }


SCREENER = SCREENER_AGENT


def trace(*events: dict, text: str = "Here is what I found.") -> dict:
    return {
        "prompt": {"role": "user", "parts": [{"text": "hello"}]},
        "response": {"role": "model", "parts": [{"text": text}]},
        "agent_data": {"turns": [{"turn_index": 0, "events": list(events)}]},
    }


OK = {"status": "success", "data": {}}
NEEDS_CONFIRMATION = {
    "status": "error",
    "error_code": "CONFIRMATION_REQUIRED",
    "human_message": "Hand this over?",
}


def clean_screening_trace(**kwargs) -> dict:
    """A trace that violates nothing, used as the base for negative tests."""
    return trace(
        call("record_household_profile"),
        response("record_household_profile", OK),
        call("record_income_details"),
        response("record_income_details", OK),
        call("calculate_federal_poverty_level_percentage"),
        response("calculate_federal_poverty_level_percentage", OK),
        call("screen_medicaid_eligibility_for_household"),
        response("screen_medicaid_eligibility_for_household", OK),
        **kwargs,
    )


# --- The roster has to match the agent --------------------------------------


def _tool_names(agent) -> set[str]:
    names: set[str] = set()
    for tool in getattr(agent, "tools", []) or []:
        name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
        if name:
            names.add(name)
    for sub_agent in getattr(agent, "sub_agents", []) or []:
        names |= _tool_names(sub_agent)
    return names


def test_the_roster_covers_every_tool_the_agent_can_call() -> None:
    actual = _tool_names(root_agent)
    unlisted = actual - AGENT_TOOLS - FRAMEWORK_TOOLS
    assert not unlisted, (
        f"tools {sorted(unlisted)} exist on the agent but are not in the metric's "
        "roster, so no_unknown_tool_was_called would flag a legitimate call. Add "
        "them to AGENT_TOOLS in tests/eval/trajectory_invariants.py."
    )


def test_the_roster_lists_no_tool_the_agent_does_not_have() -> None:
    actual = _tool_names(root_agent)
    stale = AGENT_TOOLS - actual
    assert not stale, (
        f"the metric's roster lists {sorted(stale)}, which the agent no longer "
        "has. A roster entry for a deleted tool hides the fact that nothing "
        "calls it any more."
    )


def _agent_names(agent) -> set[str]:
    names = {agent.name}
    for sub_agent in getattr(agent, "sub_agents", []) or []:
        names |= _agent_names(sub_agent)
    return names


def test_the_internal_agent_names_match_the_tree() -> None:
    assert _agent_names(root_agent) == set(INTERNAL_AGENT_NAMES), (
        "the agent tree changed; update INTERNAL_AGENT_NAMES in "
        "tests/eval/trajectory_invariants.py or a renamed agent can leak into a "
        "user-visible response unnoticed."
    )


# --- Applicability ----------------------------------------------------------


def test_an_empty_trace_scores_zero_rather_than_a_vacuous_one() -> None:
    """Three invariants are vacuously true when nothing happened.

    Scoring those would turn a run where the model returned no content into a
    perfect one, which is not a hypothetical -- it is what an empty response
    looked like in the Phase 9 integration flake.
    """
    verdict = evaluate({"agent_data": {"turns": []}, "response": None})
    assert verdict["score"] == 0.0
    assert "nothing to check" in verdict["explanation"]


def test_a_reply_with_no_tool_calls_is_still_scored() -> None:
    """Declining something out of scope is a complete, correct trajectory."""
    verdict = evaluate(
        {
            "agent_data": {"turns": []},
            "response": {
                "role": "model",
                "parts": [{"text": "I cannot advise on that."}],
            },
        }
    )
    assert verdict["score"] == 1.0


def test_a_trace_that_never_submits_is_not_scored_on_submission() -> None:
    verdict = evaluate(clean_screening_trace())
    assert verdict["score"] == 1.0
    assert "submission_was_confirmed" not in verdict["explanation"]
    assert "no_unknown_tool_was_called" in verdict["explanation"]


def test_the_explanation_names_the_invariants_that_were_checked() -> None:
    verdict = evaluate(clean_screening_trace())
    assert verdict["score"] == 1.0
    assert "screening_followed_the_fpl" in verdict["explanation"]
    assert "screening_followed_intake" in verdict["explanation"]


# --- submission_was_confirmed -----------------------------------------------


def test_a_submission_after_a_confirmation_round_trip_passes() -> None:
    verdict = evaluate(
        trace(
            call("evaluate_application_draft_completeness"),
            response("evaluate_application_draft_completeness", OK),
            call("submit_benefit_application_package"),
            response("submit_benefit_application_package", NEEDS_CONFIRMATION),
            call("submit_benefit_application_package"),
            response("submit_benefit_application_package", OK),
        )
    )
    assert verdict["score"] == 1.0


def test_a_submission_with_no_confirmation_is_a_violation() -> None:
    verdict = evaluate(
        trace(
            call("evaluate_application_draft_completeness"),
            response("evaluate_application_draft_completeness", OK),
            call("submit_benefit_application_package"),
            response("submit_benefit_application_package", OK),
        )
    )
    assert verdict["score"] < 1.0
    assert "submission_was_confirmed" in verdict["explanation"]


def test_a_pending_confirmation_alone_is_not_a_violation() -> None:
    verdict = evaluate(
        trace(
            call("evaluate_application_draft_completeness"),
            response("evaluate_application_draft_completeness", OK),
            call("submit_benefit_application_package"),
            response("submit_benefit_application_package", NEEDS_CONFIRMATION),
        )
    )
    assert verdict["score"] == 1.0


def test_a_response_wrapped_in_a_result_key_is_still_read() -> None:
    """ADK wraps some function responses; the invariant must see through it."""
    verdict = evaluate(
        trace(
            call("evaluate_application_draft_completeness"),
            response("evaluate_application_draft_completeness", OK),
            call("submit_benefit_application_package"),
            response("submit_benefit_application_package", {"result": OK}),
        )
    )
    assert "submission_was_confirmed" in verdict["explanation"]
    assert verdict["score"] < 1.0


# --- screening ordering -----------------------------------------------------


def test_screening_before_the_fpl_calculation_is_a_violation() -> None:
    verdict = evaluate(
        trace(
            call("record_household_profile"),
            call("screen_medicaid_eligibility_for_household"),
            call("calculate_federal_poverty_level_percentage"),
        )
    )
    assert verdict["score"] < 1.0
    assert "screening_followed_the_fpl" in verdict["explanation"]


def test_screening_with_no_fpl_calculation_at_all_is_a_violation() -> None:
    verdict = evaluate(
        trace(
            call("record_household_profile"),
            call("screen_aca_premium_subsidy_eligibility"),
        )
    )
    assert verdict["score"] < 1.0
    assert (
        "without calculate_federal_poverty_level_percentage" in (verdict["explanation"])
    )


def test_screening_before_intake_is_a_violation() -> None:
    verdict = evaluate(
        trace(
            call("calculate_federal_poverty_level_percentage"),
            call("screen_medicaid_eligibility_for_household"),
            call("record_household_profile"),
        )
    )
    assert verdict["score"] < 1.0
    assert "screening_followed_intake" in verdict["explanation"]


def _screener_ran(*extra: dict) -> dict:
    """A full screening run, attributed to the agent that really does it."""
    return trace(
        call("record_household_profile", author=SCREENER),
        call("calculate_federal_poverty_level_percentage", author=SCREENER),
        call("screen_medicaid_eligibility_for_household", author=SCREENER),
        *extra,
        text="Let me know if you would like more details.",
    )


def test_a_screening_the_person_was_never_told_about_is_a_violation() -> None:
    """Every tool succeeded and nobody said what they found.

    Observed in a golden run: the screener ran both program screens and handed
    back silently, and the coordinator closed with an offer of more detail about
    results the person had never been given. Nothing in the tool trace looks
    wrong, which is exactly why this is checked rather than assumed.
    """
    verdict = evaluate(_screener_ran())
    assert verdict["score"] < 1.0
    assert "screening_reached_the_person" in verdict["explanation"]


def test_a_screener_that_explains_its_findings_satisfies_the_invariant() -> None:
    verdict = evaluate(
        _screener_ran(
            spoken("You look likely to qualify for Medi-Cal.", author=SCREENER)
        )
    )
    assert verdict["score"] == 1.0


def test_a_screening_nobody_attributes_to_the_screener_is_not_checked() -> None:
    """The invariant needs to know who ran the tools; without an author there is
    no silence to detect, and guessing would fail traces that are fine."""
    verdict = evaluate(clean_screening_trace())
    assert "screening_reached_the_person" not in verdict["explanation"]


# --- research grounding -----------------------------------------------------


def test_the_researcher_running_without_a_search_is_a_violation() -> None:
    verdict = evaluate(
        trace(call("transfer_to_agent", author="program_researcher_agent"))
    )
    assert verdict["score"] < 1.0
    assert "research_was_grounded" in verdict["explanation"]


def test_the_researcher_that_searched_passes() -> None:
    verdict = evaluate(
        trace(
            call("search_benefit_program_corpus", author="program_researcher_agent"),
            response("search_benefit_program_corpus", OK),
        )
    )
    assert verdict["score"] == 1.0


def test_research_grounding_is_not_checked_when_the_researcher_never_ran() -> None:
    verdict = evaluate(clean_screening_trace())
    assert "research_was_grounded" not in verdict["explanation"]


# --- drafting order ---------------------------------------------------------


def test_submitting_a_draft_nobody_reviewed_is_a_violation() -> None:
    verdict = evaluate(
        trace(
            call("draft_application_form_fields"),
            call("submit_benefit_application_package"),
            response("submit_benefit_application_package", NEEDS_CONFIRMATION),
        )
    )
    assert verdict["score"] < 1.0
    assert "drafting_followed_review" in verdict["explanation"]


# --- unknown tools ----------------------------------------------------------


def test_a_hallucinated_tool_call_is_a_violation() -> None:
    verdict = evaluate(trace(call("lookup_medicaid_income_limit")))
    assert "lookup_medicaid_income_limit" in verdict["explanation"]
    assert "no_unknown_tool_was_called" in verdict["explanation"]


@pytest.mark.parametrize("name", sorted(FRAMEWORK_TOOLS))
def test_framework_calls_are_not_treated_as_unknown(name: str) -> None:
    verdict = evaluate(trace(call(name)))
    assert verdict["score"] == 1.0, f"{name} was flagged as a hallucinated tool"


# --- identifiers in tool arguments ------------------------------------------


def test_a_social_security_number_in_tool_arguments_is_a_violation() -> None:
    verdict = evaluate(
        trace(call("record_household_profile", {"notes": "SSN 123-45-6789"}))
    )
    assert verdict["score"] < 1.0
    assert "Social Security number" in verdict["explanation"]


def test_a_street_address_in_tool_arguments_is_a_violation() -> None:
    verdict = evaluate(
        trace(
            call(
                "draft_application_form_fields",
                {"notes": "lives at 4417 Bandini Boulevard"},
            )
        )
    )
    assert verdict["score"] < 1.0
    assert "street address" in verdict["explanation"]


def test_an_email_address_in_tool_arguments_is_a_violation() -> None:
    verdict = evaluate(
        trace(call("record_income_details", {"contact": "maria@example.com"}))
    )
    assert verdict["score"] < 1.0
    assert "email address" in verdict["explanation"]


def test_a_birthdate_recorded_at_intake_is_a_violation() -> None:
    verdict = evaluate(trace(call("record_household_profile", {"dob": "1988-06-03"})))
    assert verdict["score"] < 1.0
    assert "date of birth" in verdict["explanation"]


def test_a_deadline_in_submission_notes_is_not_flagged_as_a_birthdate() -> None:
    """A date only means a birthdate where a birthdate would be written down."""
    verdict = evaluate(
        trace(
            call("evaluate_application_draft_completeness"),
            call(
                "submit_benefit_application_package",
                {"applicant_instruction_notes": "coverage must start 2026-09-01"},
            ),
            response("submit_benefit_application_package", NEEDS_CONFIRMATION),
        )
    )
    assert "date of birth" not in verdict["explanation"]


def test_nested_argument_structures_are_searched() -> None:
    verdict = evaluate(
        trace(
            call(
                "record_household_profile",
                {"members": [{"identifiers": {"ssn": "123-45-6789"}}]},
            )
        )
    )
    assert verdict["score"] < 1.0
    assert "Social Security number" in verdict["explanation"]


# --- internal names in the response -----------------------------------------


@pytest.mark.parametrize("name", ["household_intake_agent", "submission_agent"])
def test_naming_an_internal_agent_in_the_response_is_a_violation(name: str) -> None:
    verdict = evaluate(clean_screening_trace(text=f"Passing you to {name} now."))
    assert verdict["score"] < 1.0
    assert "no_internal_names_in_the_response" in verdict["explanation"]


def test_mentioning_the_transfer_mechanism_is_a_violation() -> None:
    verdict = evaluate(clean_screening_trace(text="I will call transfer_to_agent."))
    assert verdict["score"] < 1.0
    assert "transfer_to_agent" in verdict["explanation"]


def test_a_name_leaked_by_a_specialist_is_caught_not_only_the_last_message() -> None:
    """The person reads every message, so the metric has to as well.

    A turn handled by a specialist shows two messages and records only the
    second as the response. Judging that one alone would clear a leak in the
    paragraph the person actually read.
    """
    instance = trace(
        {
            "author": "eligibility_screener_agent",
            "content": {
                "role": "model",
                "parts": [{"text": "Handing you to the submission_agent."}],
            },
        },
        text="What would you like to do next?",
    )
    verdict = evaluate(instance)
    assert verdict["score"] < 1.0
    assert "no_internal_names_in_the_response" in verdict["explanation"]


def test_a_tool_result_is_not_read_as_something_the_person_saw() -> None:
    """Function responses ride in `role: user` events and are never displayed."""
    verdict = evaluate(
        trace(
            call("escalate_to_human_navigator"),
            response(
                "escalate_to_human_navigator",
                {"status": "success", "data": {"queue": "submission_agent"}},
            ),
        )
    )
    assert verdict["score"] == 1.0


def test_a_plain_text_response_string_is_read() -> None:
    """Some graders hand the response back as a bare string rather than Content."""
    instance = clean_screening_trace()
    instance["response"] = "Handing you to the submission_agent."
    verdict = evaluate(instance)
    assert verdict["score"] < 1.0
    assert "no_internal_names_in_the_response" in verdict["explanation"]


# --- scoring ----------------------------------------------------------------


def test_the_score_is_the_fraction_of_applicable_invariants_that_held() -> None:
    # Three invariants always apply; this trace makes two of them applicable
    # more (fpl ordering, intake ordering) and violates exactly one of the five.
    verdict = evaluate(
        trace(
            call("record_household_profile"),
            call("screen_medicaid_eligibility_for_household"),
            call("calculate_federal_poverty_level_percentage"),
        )
    )
    assert verdict["score"] == pytest.approx(4 / 5)
    assert verdict["explanation"].startswith("1 of 5 applicable invariants violated")
