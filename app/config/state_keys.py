"""Canonical session-state keys.

Every write goes through ``ToolContext.state`` inside a tool rather than
through a callback. That is not a style preference: a callback that only writes
state makes ADK emit an event with actions but no content, and
``agents-cli eval run`` rejects events that have no ``content``, so every eval
case would fail on an event the agent never showed the user. State written from
inside a tool rides along on the function-response event, which is well formed.

ADK prefix conventions:

* no prefix -- scoped to the current session
* ``user:`` -- follows the user across sessions (needs a persistent session
  service; Agent Platform Sessions provides one)
* ``app:`` -- shared by every user of the app
* ``temp:`` -- dropped when the invocation ends, never persisted
"""

from __future__ import annotations

from typing import Final

# --- Session-scoped: the case being worked on right now ---------------------
HOUSEHOLD_PROFILE: Final = "household_profile"
INCOME_DETAILS: Final = "income_details"
FPL_ASSESSMENT: Final = "fpl_assessment"
ELIGIBILITY_FINDINGS: Final = "eligibility_findings"
DOCUMENT_CHECKLIST: Final = "document_checklist"
APPLICATION_DRAFT: Final = "application_draft"
DRAFT_REVIEW: Final = "draft_review"
SUBMISSION_APPROVAL_DIGEST: Final = "submission_approval_digest"
"""Fingerprint of the package a confirmation was asked about.

Written when the submission tool pauses for approval and read when the approval
comes back, so that "yes" is an answer about a specific package rather than a
standing permission. See ``app/tools/submission.py``."""

SUBMISSION_RECEIPT: Final = "submission_receipt"
ESCALATIONS: Final = "escalations"

# --- User-scoped: preferences worth remembering between sessions ------------
USER_PREFERRED_LANGUAGE: Final = "user:preferred_language"
USER_COUNTY: Final = "user:county"

# --- App-scoped: provenance every session should agree on -------------------
APP_FPL_GUIDELINE_YEAR: Final = "app:fpl_guideline_year"

# --- Invocation-scoped: never persisted -------------------------------------
TEMP_LAST_TOOL_ERROR: Final = "temp:last_tool_error"
