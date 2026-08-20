"""The three settings the safety layer reads, and the endpoint it derives.

Small module, one genuinely non-obvious function. Model Armor is regional and
has no global endpoint, and a call to the default host for a template in
``us-central1`` fails as NOT_FOUND -- which reads like a missing template rather
than a wrong host, and sends whoever is debugging it to the wrong file. Deriving
the endpoint from the template name is what removes the chance of an endpoint
setting and a template setting disagreeing; these tests are what keep the
derivation honest.

The rest is env parsing, which is boring until somebody writes ``True`` in a
tfvars file and quietly gets the opposite of the fail-open default they thought
they were changing.
"""

from __future__ import annotations

import pytest

from app.config import safety

TEMPLATE = "projects/some-project/locations/us-central1/templates/screening"


def test_the_endpoint_comes_from_the_template_name():
    assert safety.api_endpoint(TEMPLATE) == "modelarmor.us-central1.rep.googleapis.com"
    assert (
        safety.api_endpoint("projects/p/locations/europe-west4/templates/t")
        == "modelarmor.europe-west4.rep.googleapis.com"
    )


def test_an_unparseable_name_falls_back_to_the_client_default():
    """None means "let the library decide". Guessing a region here would turn a
    misconfiguration into a call to the wrong place."""
    assert safety.api_endpoint("") is None
    assert safety.api_endpoint("screening") is None
    assert safety.api_endpoint("locations/us-central1/templates/t") is None


def test_an_unset_template_is_an_empty_string_not_a_crash(monkeypatch):
    """The laptop and eval case. Screening is off; the agent still runs."""
    monkeypatch.delenv(safety.MODEL_ARMOR_TEMPLATE_ENV, raising=False)
    assert safety.armor_template() == ""


def test_the_template_is_stripped(monkeypatch):
    """It is copied out of Terraform output by a human, so it arrives with a
    newline more often than not."""
    monkeypatch.setenv(safety.MODEL_ARMOR_TEMPLATE_ENV, f"  {TEMPLATE}\n")
    assert safety.armor_template() == TEMPLATE


@pytest.mark.parametrize("value", ["true", "TRUE", " True "])
def test_fail_closed_is_opt_in_in_any_casing(monkeypatch, value):
    monkeypatch.setenv(safety.ARMOR_FAIL_CLOSED_ENV, value)
    assert safety.armor_fail_closed() is True


@pytest.mark.parametrize("value", ["", "false", "0", "yes", "no"])
def test_anything_that_is_not_true_leaves_the_default_alone(monkeypatch, value):
    """Only the exact word flips it. "yes" and "1" read like enablement and are
    not accepted, because a setting that decides whether uninsured people get
    an answer during an outage should have to be spelled out."""
    monkeypatch.setenv(safety.ARMOR_FAIL_CLOSED_ENV, value)
    assert safety.armor_fail_closed() is False


def test_the_judge_is_on_unless_switched_off(monkeypatch):
    monkeypatch.delenv(safety.JUDGE_DISABLED_ENV, raising=False)
    assert safety.judge_enabled() is True
    monkeypatch.setenv(safety.JUDGE_DISABLED_ENV, "true")
    assert safety.judge_enabled() is False
    monkeypatch.setenv(safety.JUDGE_DISABLED_ENV, "false")
    assert safety.judge_enabled() is True


def test_the_deadlines_are_pinned():
    """Both sit inline in front of a person waiting for an answer. Model Armor
    is the shorter of the two because its whole value is being faster than the
    model call it guards; the judge is longer because it is a model call, and
    the prefilter means it only runs where slow beats wrong."""
    assert safety.ARMOR_TIMEOUT_SECONDS == 4.0
    assert safety.JUDGE_TIMEOUT_SECONDS == 12.0
