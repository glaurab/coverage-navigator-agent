"""Where the corpus index lives and how much of it a single answer may quote.

The resource name is configuration, not code: it contains the project ID, which
this repository never carries. Terraform prints it (``corpus_serving_config`` in
``deployment/terraform/single-project/search_outputs.tf``) and it is set in
``.env``, which is gitignored.

Nothing here reaches the network. Building the client is
:mod:`app.tools.research`'s job, and it happens on first use so that importing
the agent -- in a unit test, in a linter, on a machine with no credentials --
does not require a data store to exist.
"""

from __future__ import annotations

import os
import re
from typing import Final

SEARCH_SERVING_CONFIG_ENV: Final = "CNAV_SEARCH_SERVING_CONFIG"
"""Full serving-config resource name, e.g.
``projects/<id>/locations/us/collections/default_collection/engines/<engine>/servingConfigs/default_search``."""

MAX_PASSAGES: Final = 4
"""Passages returned to the model per question.

The researcher's job is to answer one question and cite it, and four passages
from four documents is already more than a two-paragraph answer can use. The
real cost of a larger number is not tokens: a model given twelve passages
summarises them, and a summary of twelve sources is exactly the unattributable
blend the citation rule exists to prevent."""

MAX_PASSAGE_CHARS: Final = 1_500
"""Truncation limit for a single passage. Layout-aware chunking usually returns
less than this; the cap is for the occasional whole-section chunk out of the
Fair Pricing Act, which would otherwise dominate the context."""

SEARCH_TIMEOUT_SECONDS: Final = 20.0
"""Deadline on the search call. Past this the person is staring at a spinner,
and the honest answer -- "I could not reach my sources" -- is better than a
longer wait for the same one."""

_LOCATION: Final = re.compile(r"^projects/[^/]+/locations/(?P<location>[^/]+)/")


def serving_config() -> str:
    """Read the configured serving config resource name.

    Returns:
        The resource name, or an empty string when the corpus is not
        configured for this environment.
    """
    return os.environ.get(SEARCH_SERVING_CONFIG_ENV, "").strip()


def api_endpoint(resource_name: str) -> str | None:
    """Pick the Discovery Engine endpoint that serves a given resource.

    Regional data stores are only reachable through their regional endpoint;
    a call to the global one returns NOT_FOUND, which reads like an empty
    corpus rather than like a misconfiguration. Deriving the endpoint from the
    resource name removes the chance of the two disagreeing.

    Args:
        resource_name: A Discovery Engine resource name containing
            ``locations/<location>``.

    Returns:
        The regional endpoint host, or None to use the client default when the
        location is ``global`` or the name cannot be parsed.
    """
    match = _LOCATION.match(resource_name)
    if match is None or match.group("location") == "global":
        return None
    return f"{match.group('location')}-discoveryengine.googleapis.com"


__all__ = [
    "MAX_PASSAGES",
    "MAX_PASSAGE_CHARS",
    "SEARCH_SERVING_CONFIG_ENV",
    "SEARCH_TIMEOUT_SECONDS",
    "api_endpoint",
    "serving_config",
]
