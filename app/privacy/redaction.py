"""Strip direct identifiers out of free text before it leaves the process.

Two things this is *not*, because both are easy to assume:

It is not the whole of the privacy design. The structured side of this agent
carries no direct identifiers at all -- read :class:`app.schemas.household.HouseholdProfile`
and notice there is no name field, no date of birth, no address and no contact
detail. Household size, member ages, county and status flags are what screening
needs, and nothing more was collected. So the structured record is safe by
construction and this module never has to clean it up. What it guards is the
other path: the free text a person types, where "hi, I'm calling about my
daughter, her MRN is 4471102" arrives whether or not any field asked for it.

It is not a classifier. Every rule here is a regular expression, which means it
runs offline, in a unit test, with no credentials and no latency, and a failure
is reproducible from a string. The model-boundary classifier is Model Armor's
sensitive-data filter, which is a separate control at a separate layer; this one
exists so that the paths Model Armor does not sit on -- the memory write, the
completion upload -- are still covered by something deterministic.

Two deliberate limits, stated rather than hidden:

*Dates are only redacted when something labels them a birth date.* A regex that
hides ``1985-03-12`` also hides ``January 31, 2026``, and this agent's whole
purpose is telling people when their enrolment window closes. A missed birthday
is a privacy miss; a redacted deadline is a person losing coverage.

*Names are only redacted when something labels them a name.* There is no pattern
for "this capitalised word is a person" that does not also eat Medi-Cal, Imperial
County and Covered California. The labelled forms -- ``my name is X``,
``"first_name": "X"`` -- are the ones that actually occur.

One known over-redaction, kept on purpose: a published helpline such as
``1-800-300-1506`` matches the phone rule. That would be a bad trade on the
reply to the person, who needs that number -- so this never runs there. It runs
on what is written to Memory Bank and, from Phase 7, on what is uploaded to the
completion log, and neither of those needs to remember Covered California's
switchboard.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

MAX_DEPTH: Final = 10
"""How far :func:`redact_tree` walks into a nested structure.

Far deeper than any tool schema or message part in this agent -- the deepest is
three. The limit exists because the structures this runs on are built from model
output and from telemetry payloads, neither of which this process authored, and
unbounded recursion over somebody else's JSON is a way to hang a turn rather
than a way to be thorough. Widen it if a schema ever grows; do not remove it."""

# A date in any of the shapes a person or a JSON payload writes one.
_DATE: Final = (
    r"(?:\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"|(?i:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})"  # codespell:ignore nd
)

# Gap between a label and its value. Punctuation for the JSON and form shapes
# (``"mrn": "…"``), and a few filler words for the spoken one ("her MRN is …"),
# which is the shape this agent actually receives.
_GAP: Final = r"(?:[\s:=\"'>,\-]|\b(?i:is|was|are|of|number|no)\b){0,8}"


@dataclass(frozen=True)
class _Rule:
    """One identifier pattern and what replaces it.

    A pattern may capture a group named ``v``; if it does, only that group is
    replaced and the surrounding label survives. That matters for review: a log
    line reading ``DOB: [redacted:dob]`` says an identifier was found and
    removed, where a bare placeholder says only that something happened.
    """

    name: str
    pattern: re.Pattern[str]
    placeholder: str


def _rule(name: str, pattern: str) -> _Rule:
    return _Rule(name, re.compile(pattern), f"[redacted:{name}]")


# Order is load-bearing. Labelled forms run before bare ones so the label is
# consumed with its value, and email runs first so an address is never
# dismembered by a later numeric rule.
_RULES: Final = (
    _rule("email", r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    _rule(
        "ssn",
        r"\b(?i:ssns?|social[ _]security(?:[ _](?:number|no\.?|#))?|itin|tin)\b"
        rf"{_GAP}(?P<v>\d{{3}}[- ]?\d{{2}}[- ]?\d{{4}})\b",
    ),
    _rule("ssn", r"(?<![\d-])(?P<v>\d{3}-\d{2}-\d{4})(?![\d-])"),
    _rule(
        "mrn",
        r"\b(?i:mrn|medical[ _]record[ _](?:number|no\.?|#)|patient[ _]id)\b"
        rf"{_GAP}(?P<v>[A-Za-z0-9][A-Za-z0-9-]{{3,}})",
    ),
    _rule(
        "member-id",
        r"\b(?i:(?:member|policy|case|account|beneficiary|cin|medi-?cal)"
        r"[ _]?(?:id|no\.?|number|#))\b"
        rf"{_GAP}(?P<v>[A-Za-z0-9][A-Za-z0-9-]{{3,}})",
    ),
    _rule(
        "phone",
        r"(?<![\d-])(?P<v>(?:\+?1[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])"
        r"\d{3}[ .-]?\d{4})(?![\d-])",
    ),
    _rule(
        "dob",
        r"\b(?i:d\.?o\.?b\.?|dates?[ _]of[ _]birth|birth[ _]?dates?|birthdays?"
        r"|born(?:[ _]on)?)\b"
        rf"{_GAP}(?P<v>{_DATE})",
    ),
    _rule(
        "name",
        r"\b(?i:my name is|name'?s|call me|(?:full|first|last|given|family"
        r"|applicant|patient|legal)[ _]?names?|names?)\b"
        # \u2019 is the curly apostrophe, written as an escape rather than
        # literally: names carrying one (O'Brien as a word processor renders it)
        # must match, and the literal character is indistinguishable from the
        # straight quote beside it in a diff.
        rf"{_GAP}(?P<v>[A-Z][\w'\u2019.-]*(?:[ -][A-Z][\w'\u2019.-]*){{0,3}})",
    ),
    _rule(
        "address",
        # Between the house number and the suffix: one to four words, each
        # starting with a letter. Both bounds earn their place -- requiring at
        # least one word stops "2 dr appointments" reading as an address, and
        # requiring a letter stops the run swallowing a second number on its
        # way to a later suffix ("2 dr appointments and 3 pl of paperwork").
        r"\b(?P<v>\d{1,6}\s+(?:[A-Za-z][\w'\u2019.-]*\s+){1,4}"
        r"(?i:street|st|avenue|ave|road|rd|boulevard|blvd|drive|dr|lane|ln"
        r"|court|ct|way|place|pl|terrace|ter|circle|cir|highway|hwy|parkway"
        r"|pkwy)\b\.?"
        r"(?:[\s,]*(?i:#|apt\.?|apartment|unit|ste\.?|suite)\s*[\w-]+)?)",
    ),
    _rule(
        "address",
        r"\b(?i:p\.?\s?o\.?\s+box|post\s+office\s+box)\b\s*(?P<v>[\w-]+)",
    ),
    _rule(
        "zip",
        r"\b(?i:zip|zip[ _]?code|postal[ _]?code)\b"
        rf"{_GAP}(?P<v>\d{{5}}(?:-\d{{4}})?)\b",
    ),
    _rule("zip", r"\b(?i:CA|California)\s*,?\s+(?P<v>\d{5}(?:-\d{4})?)\b"),
)


@dataclass(frozen=True)
class Redaction:
    """The cleaned text and a tally of what was taken out of it.

    The tally is the reportable part. It names categories and counts, never
    values, so it is safe to log and safe to assert on in a test -- which is how
    "the memory write path removed a phone number" becomes something CI can
    check rather than something a reviewer has to eyeball.
    """

    text: str
    counts: Mapping[str, int]

    @property
    def changed(self) -> bool:
        """Whether anything was removed."""
        return bool(self.counts)


def _apply(rule: _Rule, text: str) -> tuple[str, int]:
    """Run one rule over text, returning the result and the number of hits."""
    hits = 0
    has_value_group = "v" in rule.pattern.groupindex

    def replace(match: re.Match[str]) -> str:
        nonlocal hits
        hits += 1
        whole = match.group(0)
        if not has_value_group or match.start("v") < 0:
            return rule.placeholder
        offset = match.start(0)
        head = whole[: match.start("v") - offset]
        tail = whole[match.end("v") - offset :]
        return f"{head}{rule.placeholder}{tail}"

    return rule.pattern.sub(replace, text), hits


def redact(text: str) -> Redaction:
    """Remove direct identifiers from a piece of free text.

    Args:
        text: The text to clean. Passed through unchanged if it is empty.

    Returns:
        A :class:`Redaction` holding the cleaned text and a per-category count
        of what was replaced. The count is empty when nothing matched.
    """
    if not text:
        return Redaction(text=text, counts={})

    counts: dict[str, int] = {}
    for rule in _RULES:
        text, hits = _apply(rule, text)
        if hits:
            counts[rule.name] = counts.get(rule.name, 0) + hits
    return Redaction(text=text, counts=counts)


def redact_tree(value: Any) -> tuple[Any, dict[str, int]]:
    """Redact every string inside a nested structure, without mutating it.

    Tool arguments and telemetry payloads are not flat -- a list of notes, a
    nested object and a JSON tool response are all normal shapes -- so a
    redactor that only looked at top-level strings would be a redactor with a
    documented bypass. Dicts and lists are rebuilt rather than edited in place,
    because both callers hand this something they do not own: the plugin gets
    the model's argument dict, and the completion hook gets the objects the
    instrumentation is still using to build its span.

    Args:
        value: Any structure. Non-string leaves are returned as they are, which
            keeps an int an int rather than turning the whole tree into text.

    Returns:
        A pair of the cleaned structure and a per-category tally of what was
        removed. The tally is empty when nothing matched.
    """
    counts: dict[str, int] = {}
    return _walk(value, counts, 0), counts


def _walk(value: Any, counts: dict[str, int], depth: int) -> Any:
    """Recursive half of :func:`redact_tree`; ``counts`` is mutated."""
    if depth > MAX_DEPTH:
        return value
    if isinstance(value, str):
        result = redact(value)
        for category, hits in result.counts.items():
            counts[category] = counts.get(category, 0) + hits
        return result.text
    if isinstance(value, dict):
        return {key: _walk(item, counts, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        cleaned = [_walk(item, counts, depth + 1) for item in value]
        return tuple(cleaned) if isinstance(value, tuple) else cleaned
    return value


__all__ = ["MAX_DEPTH", "Redaction", "redact", "redact_tree"]
