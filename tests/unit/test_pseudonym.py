"""The grouping key: stable enough to be useful, opaque enough to be safe.

Both halves fail silently. A pseudonym that is not stable makes every analytics
answer wrong without making any query error, and one that is reversible makes
the log export a list of case numbers without making anything look different.

The reversibility half is the reason for the salt, and it is worth being precise
about the threat: the input space here is small and enumerable. County case
numbers, member ids and email addresses are all guessable at scale, so a plain
``sha256(user_id)`` is a dictionary attack, not a one-way function. The tests
below pin that changing the salt changes every output, which is the observable
consequence of the salt actually being in the hash.

The fallback path gets its own tests because it is the one that runs when
somebody misconfigures a deployment, and there are three ways to fall back --
two of which are worse than useless.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from app.privacy import pseudonym
from app.privacy.pseudonym import (
    DIGEST_CHARS,
    PREFIX,
    SALT_ENV,
    SALT_SECRET_ENV,
    pseudonymise,
    reset_salt_cache,
)

USER = "case-4471102@fresnocountyca.gov"


@pytest.fixture(autouse=True)
def clean_salt(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A known salt per test, and no cached one left behind.

    The salt is resolved once per process on purpose, so without this every
    test after the first would be measuring the first test's environment.
    """
    monkeypatch.delenv(SALT_SECRET_ENV, raising=False)
    monkeypatch.setenv(SALT_ENV, "test-salt")
    reset_salt_cache()
    yield
    reset_salt_cache()


def test_the_same_person_gets_the_same_key() -> None:
    """Without this, "how many turns did one screening take" has no answer."""
    assert pseudonymise(USER) == pseudonymise(USER)


def test_different_people_get_different_keys() -> None:
    assert pseudonymise(USER) != pseudonymise("case-4471103@fresnocountyca.gov")


def test_the_identifier_does_not_survive_into_the_key() -> None:
    key = pseudonymise(USER)
    assert key is not None
    assert USER not in key
    assert "4471102" not in key
    assert "fresnocountyca" not in key


def test_the_key_is_marked_as_one() -> None:
    """A raw id that leaks into this field should be obvious on sight rather
    than blending in with the pseudonyms around it."""
    key = pseudonymise(USER)
    assert key is not None
    assert key.startswith(PREFIX)
    assert len(key) == len(PREFIX) + DIGEST_CHARS
    assert all(character in "0123456789abcdef" for character in key[len(PREFIX) :])


def test_the_salt_is_actually_in_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    """The observable consequence of a keyed HMAC. Without it the mapping is a
    dictionary attack on an enumerable input space, not a one-way function."""
    first = pseudonymise(USER)

    monkeypatch.setenv(SALT_ENV, "a-different-salt")
    reset_salt_cache()
    second = pseudonymise(USER)

    assert first != second


def test_no_identifier_means_no_key() -> None:
    """Hashing the empty string would give every anonymous session the same key,
    which reads in BigQuery as one extraordinarily busy user."""
    assert pseudonymise(None) is None
    assert pseudonymise("") is None


def test_the_salt_is_resolved_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """It is a network call in a deployment, on a path that runs several times
    per turn."""
    calls = 0

    class _Client:
        def __init__(self) -> None:
            nonlocal calls
            calls += 1

        def access_secret_version(self, *, name: str) -> object:
            class _Response:
                class payload:
                    data = b"secret-salt"

            return _Response()

    monkeypatch.delenv(SALT_ENV, raising=False)
    monkeypatch.setenv(SALT_SECRET_ENV, "projects/p/secrets/s/versions/1")
    monkeypatch.setattr(
        "google.cloud.secretmanager.SecretManagerServiceClient", _Client
    )
    reset_salt_cache()

    pseudonymise(USER)
    pseudonymise("someone-else")
    pseudonymise(USER)

    assert calls == 1


def test_the_secret_manager_salt_is_the_one_that_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Client:
        def access_secret_version(self, *, name: str) -> object:
            class _Response:
                class payload:
                    data = b"test-salt"

            return _Response()

    monkeypatch.delenv(SALT_ENV, raising=False)
    monkeypatch.setenv(SALT_SECRET_ENV, "projects/p/secrets/s/versions/1")
    monkeypatch.setattr(
        "google.cloud.secretmanager.SecretManagerServiceClient", _Client
    )
    reset_salt_cache()
    from_secret = pseudonymise(USER)

    monkeypatch.delenv(SALT_SECRET_ENV, raising=False)
    monkeypatch.setenv(SALT_ENV, "test-salt")
    reset_salt_cache()

    assert from_secret == pseudonymise(USER)


def test_an_unreachable_secret_loses_linkage_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Three ways to fall back, and two of them are worse than useless: hashing
    unsalted defeats the point, and returning the raw id is the exact leak this
    module exists to prevent. Losing cross-restart linkage is the recoverable
    one, so that is the one it does -- loudly."""

    def explode() -> object:
        raise RuntimeError("permission denied")

    monkeypatch.delenv(SALT_ENV, raising=False)
    monkeypatch.setenv(SALT_SECRET_ENV, "projects/p/secrets/s/versions/1")
    monkeypatch.setattr(
        "google.cloud.secretmanager.SecretManagerServiceClient", explode
    )
    reset_salt_cache()

    with caplog.at_level(logging.ERROR):
        key = pseudonymise(USER)

    assert key is not None
    assert USER not in key
    assert "could not read the pseudonymisation salt" in caplog.text


def test_an_unconfigured_salt_is_an_error_not_a_shrug(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """In a deployment it means the analytics are quietly worthless, which is
    exactly the kind of thing nobody notices at WARNING."""
    monkeypatch.delenv(SALT_ENV, raising=False)
    monkeypatch.delenv(SALT_SECRET_ENV, raising=False)
    reset_salt_cache()

    with caplog.at_level(logging.ERROR):
        key = pseudonymise(USER)

    assert key is not None
    assert USER not in key
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_a_generated_salt_is_still_a_salt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Within one process the key still has to be stable, or a single
    conversation splits into one 'user' per turn."""
    monkeypatch.delenv(SALT_ENV, raising=False)
    monkeypatch.delenv(SALT_SECRET_ENV, raising=False)
    reset_salt_cache()

    assert pseudonymise(USER) == pseudonymise(USER)


def test_the_module_does_not_import_the_client_until_it_needs_one() -> None:
    """Unit tests, the eval runner and the playground all import this module.
    None of them should pay for a client library they will not use."""
    source = pseudonym.__file__
    assert source is not None
    with open(source, encoding="utf-8") as handle:
        header = handle.read().split("def _salt", 1)[0]
    assert "from google.cloud import secretmanager" not in header
