"""A stable, unlinkable stand-in for whoever is on the other end.

The analytics questions worth asking are per-person: how many turns does a
screening take, how often does somebody come back, which programs does one
household get screened against. Every one of those needs a grouping key, and the
obvious key -- the ``user_id`` the calling application supplies -- is the one
thing that must not land in BigQuery. For this agent it is very likely a
Medi-Cal case number, a county-portal login or an email address.

So the records carry ``HMAC-SHA256(salt, user_id)`` truncated to 16 hex
characters. Two properties, and they are the whole design:

* **Stable.** The same person is the same key across turns, sessions and
  months, so the questions above have answers.
* **Unlinkable without the salt.** The input space is small enough to brute
  force -- an attacker with the log export and a list of county case numbers
  could hash their way through it in minutes. A keyed HMAC with a secret salt
  is what closes that, and it is the reason the salt lives in Secret Manager
  rather than in the deployment's environment variables.

**Where the salt comes from, in order.** ``CNAV_PSEUDONYM_SALT`` if set, for
local development and tests. Otherwise the Secret Manager version named by
``CNAV_PSEUDONYM_SALT_SECRET``, fetched once and held for the life of the
process. Otherwise a random salt generated at startup.

That last fallback is deliberate and it is the safe direction. A missing salt
could fail three ways: hash without one (defeats the point), fall back to the
raw id (the exact leak this exists to prevent), or lose cross-restart linkage.
Only the third is recoverable, so that is the one it does -- loudly, at
``ERROR``, because in a deployment it means the secret is misconfigured and the
analytics are quietly worthless.

Rotating the salt rotates every pseudonym. That is the intended behaviour of a
rotation, not a bug: history before the rotation stops being joinable to history
after it. Terraform therefore pins one version rather than tracking ``latest``.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import logging
import os
import secrets
from typing import Final

logger = logging.getLogger(__name__)

SALT_ENV: Final = "CNAV_PSEUDONYM_SALT"
"""A literal salt. Local development and tests only -- in a deployment this
would put the secret in the environment of the process, which is what
:data:`SALT_SECRET_ENV` exists to avoid."""

SALT_SECRET_ENV: Final = "CNAV_PSEUDONYM_SALT_SECRET"
"""Resource name of the Secret Manager version holding the salt, e.g.
``projects/123/secrets/cnav-pseudonym-salt/versions/1``. Written by Terraform;
see ``deployment/terraform/single-project/secrets.tf``."""

DIGEST_CHARS: Final = 16
"""Hex characters kept from the digest.

64 bits. The collision probability across a million users is around 3e-8, and a
collision merges two people in an analytics query rather than exposing either --
so this trades an invisible risk for a key that fits in a log line."""

PREFIX: Final = "u_"
"""Marks a value as a pseudonym, so a raw id that leaks into one of these fields
is obvious on sight rather than blending in."""


@functools.lru_cache(maxsize=1)
def _salt() -> bytes:
    """Resolve the salt once per process.

    Returns:
        The salt bytes. Never empty -- a random salt is generated rather than
        hashing unsalted or falling back to the raw identifier.
    """
    literal = os.environ.get(SALT_ENV)
    if literal:
        return literal.encode("utf-8")

    resource = os.environ.get(SALT_SECRET_ENV)
    if resource:
        try:
            # Imported here rather than at module scope: the unit tests, the
            # eval runner and the playground all import this module, and none
            # of them should pay for a client library they will not use.
            from google.cloud import secretmanager

            client = secretmanager.SecretManagerServiceClient()
            response = client.access_secret_version(name=resource)
            logger.info("pseudonymisation salt loaded from Secret Manager")
            return response.payload.data
        except Exception:
            logger.exception(
                "could not read the pseudonymisation salt from %s; falling back "
                "to a per-process salt, so analytics will not join across "
                "restarts",
                resource,
            )
    else:
        logger.error(
            "%s is not set. Pseudonyms will not be stable across restarts, "
            "which makes per-user analytics meaningless. This is the safe "
            "failure, not an acceptable configuration.",
            SALT_SECRET_ENV,
        )

    return secrets.token_bytes(32)


def pseudonymise(user_id: str | None) -> str | None:
    """Turn a caller-supplied user id into a stable pseudonym.

    Args:
        user_id: Whatever the calling application uses to identify the person.
            Treated as an identifier regardless of what it looks like.

    Returns:
        ``u_`` followed by 16 hex characters, or None if there was no id --
        absent rather than a hash of the empty string, which would give every
        anonymous session the same key and look like one very busy user.
    """
    if not user_id:
        return None
    digest = hmac.new(_salt(), user_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{PREFIX}{digest[:DIGEST_CHARS]}"


def reset_salt_cache() -> None:
    """Forget the resolved salt. For tests, which change the environment."""
    _salt.cache_clear()


__all__ = [
    "DIGEST_CHARS",
    "PREFIX",
    "SALT_ENV",
    "SALT_SECRET_ENV",
    "pseudonymise",
    "reset_salt_cache",
]
