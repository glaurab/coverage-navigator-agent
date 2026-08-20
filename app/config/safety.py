"""Where the safety controls are configured, and how they behave when they break.

Two settings here decide more than the rest of the module put together.

**The Model Armor template resource name** is configuration rather than code for
the same reason the search serving config is: it carries the project ID, and this
repository never does. Terraform prints it (``model_armor_template`` in
``deployment/terraform/single-project/safety_outputs.tf``); unset, the plugin
disables itself and says so once, which is the right behaviour for a laptop and
for an eval run.

**Fail-open or fail-closed** is the genuinely contestable one, so the reasoning
is written down rather than left in the default value.

This agent fails *open*: if Model Armor is unreachable or times out, the turn
proceeds and the failure is logged and counted. That is the wrong default for a
system where the model can act on the world unsupervised, and the right one here,
because of what is actually on each side of the trade:

* Cost of failing open -- a prompt-injection or jailbreak attempt reaches the
  model for as long as the outage lasts. The damage that attempt can do is
  bounded by controls that do not depend on Model Armor: the constitution is
  attached to every agent, the tools cannot be reached by the wrong agent, no
  tool writes to a real benefits system, and the one irreversible action pauses
  for human approval bound to a package hash.
* Cost of failing closed -- every person trying to find health coverage is told
  "I can't help you right now" for the duration of an outage in a filtering
  service. These are people who are uninsured and have usually already been
  turned away once.

Set ``CNAV_ARMOR_FAIL_CLOSED=true`` to invert it. The knob exists because the
right answer depends on the deployment, not because the default is uncertain.
"""

from __future__ import annotations

import os
import re
from typing import Final

MODEL_ARMOR_TEMPLATE_ENV: Final = "CNAV_MODEL_ARMOR_TEMPLATE"
"""Full template resource name, e.g.
``projects/<id>/locations/us-central1/templates/coverage-navigator-guard``."""

ARMOR_FAIL_CLOSED_ENV: Final = "CNAV_ARMOR_FAIL_CLOSED"
"""Set to ``true`` to block the turn when Model Armor itself fails."""

JUDGE_DISABLED_ENV: Final = "CNAV_JUDGE_DISABLED"
"""Set to ``true`` to switch off the constitutional judge. For eval runs that
grade the raw agent, and for local debugging of a reply the judge rewrites."""

ARMOR_TIMEOUT_SECONDS: Final = 4.0
"""Deadline on each Model Armor call.

Short on purpose. This sits inline on the request path, twice per turn, in front
of a person waiting for an answer -- and its whole value proposition is that it
is faster than the model call it guards. Past four seconds the honest move is to
give up on the check rather than to add its latency to the model's."""

JUDGE_TIMEOUT_SECONDS: Final = 12.0
"""Deadline on the constitutional judge. Longer than Model Armor's because it is
a model call, and because the deterministic prefilter means it only runs on the
responses where being slow is better than being wrong."""

_LOCATION: Final = re.compile(r"^projects/[^/]+/locations/(?P<location>[^/]+)/")


def armor_template() -> str:
    """Read the configured Model Armor template resource name.

    Returns:
        The resource name, or an empty string when no template is configured
        for this environment.
    """
    return os.environ.get(MODEL_ARMOR_TEMPLATE_ENV, "").strip()


def armor_fail_closed() -> bool:
    """Whether a Model Armor outage should block turns. See the module docstring.

    Returns:
        True to block the turn when the check cannot be completed.
    """
    return os.environ.get(ARMOR_FAIL_CLOSED_ENV, "").strip().lower() == "true"


def judge_enabled() -> bool:
    """Whether the constitutional judge runs.

    Returns:
        True unless it has been explicitly switched off.
    """
    return os.environ.get(JUDGE_DISABLED_ENV, "").strip().lower() != "true"


def api_endpoint(resource_name: str) -> str | None:
    """Pick the Model Armor endpoint that serves a given template.

    Model Armor is regional and has no global endpoint: a call to the default
    host for a template in ``us-central1`` fails, and it fails as NOT_FOUND,
    which reads like a missing template rather than a wrong host. Deriving the
    endpoint from the resource name removes the chance of the two disagreeing.

    Args:
        resource_name: A template resource name containing ``locations/<loc>``.

    Returns:
        The regional endpoint host, or None when the name cannot be parsed and
        the client default is the only option left.
    """
    match = _LOCATION.match(resource_name)
    if match is None:
        return None
    return f"modelarmor.{match.group('location')}.rep.googleapis.com"


__all__ = [
    "ARMOR_FAIL_CLOSED_ENV",
    "ARMOR_TIMEOUT_SECONDS",
    "JUDGE_DISABLED_ENV",
    "JUDGE_TIMEOUT_SECONDS",
    "MODEL_ARMOR_TEMPLATE_ENV",
    "api_endpoint",
    "armor_fail_closed",
    "armor_template",
    "judge_enabled",
]
