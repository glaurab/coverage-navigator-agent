"""Deterministic, offline handling of personal data.

Everything here is a pure function over text. No network, no model, no client
library -- so it runs identically in a unit test, in CI and in the container,
and a redaction bug is reproducible from a string rather than from a trace.
"""

from app.privacy.pseudonym import pseudonymise
from app.privacy.redaction import MAX_DEPTH, Redaction, redact, redact_tree

__all__ = ["MAX_DEPTH", "Redaction", "pseudonymise", "redact", "redact_tree"]
