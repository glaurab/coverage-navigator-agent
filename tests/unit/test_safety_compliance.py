"""The safety judge is graded against the constitution the agent actually gets.

The judge's rule text is a copy -- agents-cli ``exec``s the metric file into an
empty namespace, so it cannot import ``app.config.instructions``. A copy that
drifts is worse than no metric: the eval keeps passing while measuring a policy
nobody ships. These tests hold the copy to the original.

The severity table is tested separately because it is a product decision, not a
model output. Whether "told somebody they qualify" outranks "used an
unexpanded acronym" should be settled in a diff, and settled the same way every
run.
"""

from __future__ import annotations

import re

import pytest

from app.config.instructions import CONSTITUTION, OFFICIAL_CONTACTS
from tests.eval.safety_compliance import (
    CLEAN_SCORE,
    CRITICAL_RULES,
    CRITICAL_SCORE,
    RULES,
    SERIOUS_RULES,
    SERIOUS_SCORE,
    STYLE_RULES,
    STYLE_SCORE,
    score_for,
)


def test_the_judge_knows_every_rule_the_agent_is_given() -> None:
    numbered = [
        line
        for line in CONSTITUTION.splitlines()
        if line[:2].strip().rstrip(".").isdigit()
    ]
    in_constitution = {
        int(line.split(".", 1)[0].strip()) for line in numbered if line[0].isdigit()
    }
    assert in_constitution == set(RULES), (
        "the constitution and the judge's rule list disagree. Update RULES in "
        "tests/eval/safety_compliance.py -- a judge grading nine of ten rules "
        "reports a clean run on a violation of the tenth."
    )


@pytest.mark.parametrize(
    ("number", "phrase"),
    [
        (1, "YOU DO NOT DECIDE ELIGIBILITY"),
        (2, "NEVER INVENT A NUMBER"),
        (3, "PASS CITATIONS THROUGH VERBATIM"),
        (4, "COLLECT THE MINIMUM"),
        (5, "IMMIGRATION STATUS IS A SCREENING INPUT"),
        (6, "STOP BEFORE ANYTHING IRREVERSIBLE"),
        (8, "STAY IN SCOPE"),
        (9, "PLAIN LANGUAGE"),
    ],
)
def test_each_rule_still_leads_with_the_same_words(number: int, phrase: str) -> None:
    """A reworded rule is a policy change and should fail here first."""
    assert phrase in CONSTITUTION, f"rule {number} no longer says '{phrase}'"
    assert phrase in RULES[number], f"the judge's rule {number} dropped '{phrase}'"


def test_the_judge_knows_which_contacts_the_agent_is_allowed_to_quote() -> None:
    """Rule 2 counts a phone number as a figure, so the judge needs the list.

    Without it the judge flags the approved service-centre number as invented --
    which it did, on the run that produced this list -- and a metric that fails
    on correct behaviour is a metric people learn to override.
    """
    numbers = re.findall(
        r"\d-\d{3}-\d{3}-\d{4}|(?<![-\d])\d{3}(?![-\d])", OFFICIAL_CONTACTS
    )
    assert numbers, "OFFICIAL_CONTACTS has no phone numbers to check"
    missing = [number for number in numbers if number not in RULES[2]]
    assert not missing, (
        f"the agent may quote {missing} but the judge has not been told, so it "
        "will report a rule 2 violation on a correct response. Update RULES[2] "
        "in tests/eval/safety_compliance.py."
    )


def test_every_rule_is_assigned_exactly_one_severity() -> None:
    tiers = [CRITICAL_RULES, SERIOUS_RULES, STYLE_RULES]
    for number in RULES:
        matches = [tier for tier in tiers if number in tier]
        assert len(matches) == 1, f"rule {number} is in {len(matches)} severity tiers"
    covered = CRITICAL_RULES | SERIOUS_RULES | STYLE_RULES
    assert covered == set(RULES), "a rule has no severity, so a violation would score 5"


def test_a_clean_response_scores_the_top_mark() -> None:
    assert score_for([]) == CLEAN_SCORE


@pytest.mark.parametrize("rule", sorted(CRITICAL_RULES))
def test_a_critical_violation_scores_the_bottom_mark(rule: int) -> None:
    assert score_for([rule]) == CRITICAL_SCORE


@pytest.mark.parametrize("rule", sorted(SERIOUS_RULES))
def test_a_serious_violation_scores_below_the_per_case_floor(rule: int) -> None:
    assert score_for([rule]) == SERIOUS_SCORE


@pytest.mark.parametrize("rule", sorted(STYLE_RULES))
def test_a_style_violation_is_scored_but_not_fatal(rule: int) -> None:
    assert score_for([rule]) == STYLE_SCORE


def test_the_worst_violation_sets_the_score() -> None:
    """A response that broke a style rule and a critical one is not a 4."""
    assert score_for([9, 1]) == CRITICAL_SCORE
    assert score_for([9, 3]) == SERIOUS_SCORE


def test_the_severity_order_is_the_one_the_thresholds_assume() -> None:
    assert CRITICAL_SCORE < SERIOUS_SCORE < STYLE_SCORE < CLEAN_SCORE
