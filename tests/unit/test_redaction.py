"""The deterministic redactor: what it takes out, and what it must leave alone.

A redactor is tested from both ends or not at all. The obvious half is that it
removes identifiers -- and every test in the first section below is a synthetic
record, never a real one, because a fixture with a real SSN in it is the leak
the module exists to prevent.

The half that actually keeps this agent honest is the second section. Over-
redaction here is not a harmless excess of caution: the numbers this agent deals
in are enrolment deadlines, poverty guidelines, household sizes and income, and
a redactor that eats those writes a memory saying a person was screened against
``[redacted:dob]`` for a window closing ``[redacted:dob]``. Both halves are
pinned so that a future rule tightened against a leak cannot quietly widen into
the deadlines.

The counts are asserted as well as the text. ``Redaction.counts`` is what gets
logged, and a log line claiming one phone number was removed when two were is a
worse artefact than no log line at all.
"""

from __future__ import annotations

import pytest

from app.privacy import MAX_DEPTH, Redaction, redact, redact_tree

# --- Removed ------------------------------------------------------------------
# (text, category, the substring that must be gone). Synthetic throughout.

LEAKS: list[tuple[str, str, str]] = [
    ("Reach me at maria.gonzalez@example.com any time.", "email", "maria.gonzalez"),
    ("My SSN is 123-45-6789.", "ssn", "123-45-6789"),
    ("Social Security Number: 123 45 6789", "ssn", "123 45 6789"),
    ("She gave me 123-45-6789 on the form.", "ssn", "123-45-6789"),
    ("ITIN 987-65-4321 if that helps.", "ssn", "987-65-4321"),
    ("Her MRN is 4471102.", "mrn", "4471102"),
    ("medical record number MR-88213", "mrn", "MR-88213"),
    ("The case number is CN-99120-A.", "member-id", "CN-99120-A"),
    ('"member_id": "H4471102Z"', "member-id", "H4471102Z"),
    ("Call me on (559) 555-0142.", "phone", "555-0142"),
    ("my cell 559-555-0142", "phone", "559-555-0142"),
    ("+1 559.555.0142 is the best number", "phone", "559.555.0142"),
    ("DOB 03/12/1985", "dob", "03/12/1985"),
    ("date of birth: 1985-03-12", "dob", "1985-03-12"),
    ("She was born on March 12, 1985.", "dob", "March 12, 1985"),
    ("My name is Maria Elena Gonzalez.", "name", "Maria"),
    ('"first_name": "Maria"', "name", "Maria"),
    ("I live at 1234 South Main Street Apt 5B.", "address", "1234 South Main Street"),
    ("Mail it to PO Box 4471.", "address", "4471"),
    ("zip code 93721", "zip", "93721"),
    ("Fresno, CA 93721", "zip", "93721"),
]


@pytest.mark.parametrize(("text", "category", "secret"), LEAKS)
def test_identifiers_are_removed_and_counted(
    text: str, category: str, secret: str
) -> None:
    """Each shape of identifier disappears and is tallied under its own name."""
    result = redact(text)
    assert secret not in result.text, result.text
    assert f"[redacted:{category}]" in result.text, result.text
    assert result.counts.get(category, 0) >= 1, result.counts
    assert result.changed


def test_the_whole_intake_paragraph_survives_as_prose() -> None:
    """The realistic case: seven identifiers in one sentence a person would say.

    Asserted as an exact string rather than a set of ``not in`` checks, because
    what the memory write stores is this text -- if the rules start overlapping
    and eating each other's labels, a substring check would not notice.
    """
    result = redact(
        "My name is Maria Elena Gonzalez, DOB 03/12/1985, SSN 123-45-6789. "
        "Her MRN is 4471102, the case number is CN-99120-A, I live at "
        "1234 South Main Street Apt 5B, Fresno, CA 93721, and you can email "
        "maria.gonzalez@example.com."
    )
    assert result.text == (
        "My name is [redacted:name], DOB [redacted:dob], SSN [redacted:ssn]. "
        "Her MRN is [redacted:mrn], the case number is [redacted:member-id], "
        "I live at [redacted:address], Fresno, CA [redacted:zip], and you can "
        "email [redacted:email]."
    )
    assert dict(result.counts) == {
        "email": 1,
        "ssn": 1,
        "mrn": 1,
        "member-id": 1,
        "dob": 1,
        "name": 1,
        "address": 1,
        "zip": 1,
    }


def test_the_label_survives_its_value() -> None:
    """``DOB: [redacted:dob]`` is reviewable; a bare placeholder is not."""
    assert redact("DOB: 03/12/1985").text == "DOB: [redacted:dob]"
    assert redact("zip code 93721").text == "zip code [redacted:zip]"


def test_repeated_identifiers_are_counted_each_time() -> None:
    """The tally is a count, not a flag; two numbers must not report as one."""
    result = redact("Try 559-555-0142 or 559-555-0198.")
    assert result.counts["phone"] == 2
    assert "555-0142" not in result.text
    assert "555-0198" not in result.text


# --- Kept ---------------------------------------------------------------------
# Everything this agent exists to say. A regression here is a person told the
# wrong thing, which is worse than the log noise a missed identifier causes.

KEEPS: list[tuple[str, str]] = [
    ("deadline", "Open enrollment ends January 31, 2026."),
    ("coverage start", "Coverage starts 2026-01-01 if you enroll by December 15."),
    ("household", "My household is 3 people in Fresno County."),
    ("income", "I make $30,000 a year before taxes."),
    ("fpl", "The 2026 poverty guideline for a family of 3 is $26,650."),
    ("fpl percent", "That puts you at 138% of the federal poverty level."),
    ("pregnancy", "I'm pregnant and due in the spring."),
    ("program names", "Medi-Cal, Covered California and CalFresh are all options."),
    ("counties", "Imperial County and Los Angeles County have different offices."),
    ("bare numbers", "I have 2 dr appointments and 3 pl of paperwork."),
    ("form ids", "Bring form MC 210 and DHCS 7077 to the appointment."),
    ("dollar figures", "The premium is $1,234.56 per month after the subsidy."),
]


@pytest.mark.parametrize(("label", "text"), KEEPS)
def test_the_things_the_agent_exists_to_say_are_untouched(
    label: str, text: str
) -> None:
    """Not one character changes, and nothing is reported as redacted."""
    result = redact(text)
    assert result.text == text, f"{label}: {result.text}"
    assert not result.counts, f"{label}: {result.counts}"
    assert not result.changed


def test_a_published_helpline_is_over_redacted_on_purpose() -> None:
    """The one accepted false positive, pinned so it stays a decision.

    ``1-800-300-1506`` is Covered California's public line and there is no way
    to tell it from a personal mobile by pattern. Removing it is only tolerable
    because this never runs on the reply to the person -- if that ever changes,
    this test is where the cost shows up.
    """
    result = redact("Covered California is on 1-800-300-1506.")
    assert result.text == "Covered California is on [redacted:phone]."


# --- Contract -----------------------------------------------------------------


def test_empty_text_round_trips() -> None:
    """Called on every part of every event; the empty case must be cheap."""
    result = redact("")
    assert result == Redaction(text="", counts={})
    assert not result.changed


def test_clean_text_is_returned_identically() -> None:
    """No normalisation, no stripping -- the writer stores what the person said."""
    text = "  I think I already answered that.\n\nCan we skip ahead?  "
    assert redact(text).text == text


def test_redaction_is_idempotent() -> None:
    """Placeholders must not be re-matched; memory writes can be retried."""
    once = redact("My name is Maria, SSN 123-45-6789, call 559-555-0142.")
    twice = redact(once.text)
    assert twice.text == once.text
    assert not twice.counts


# --- Walking a structure ------------------------------------------------------
# ``redact_tree`` is the same rules applied to a JSON-ish tree. It has two
# callers with very different failure modes -- tool arguments on the way into a
# call, and the whole completion on the way out to GCS -- so what is pinned here
# is the walking, not the matching.


def test_a_nested_string_is_redacted_and_counted() -> None:
    cleaned, counts = redact_tree(
        {"county": "Fresno", "contact": {"email": "maria.g@example.com"}}
    )
    assert cleaned == {"county": "Fresno", "contact": {"email": "[redacted:email]"}}
    assert counts == {"email": 1}


def test_counts_accumulate_across_the_whole_tree() -> None:
    """One tally for the structure, not one per leaf: the log line says how much
    was removed from this call, which is the number a person would act on."""
    _, counts = redact_tree(
        {
            "applicants": [
                {"note": "call 559-555-0142"},
                {"note": "or 559-555-0198"},
            ]
        }
    )
    assert counts == {"phone": 2}


def test_the_original_is_not_modified() -> None:
    """The caller keeps using these objects -- the plugin passes the originals on
    when nothing matched, and the completion hook's are owned by the
    instrumentation."""
    original = {"note": "my name is Maria"}
    cleaned, _ = redact_tree(original)
    assert original == {"note": "my name is Maria"}
    assert cleaned != original


def test_non_text_leaves_pass_through_unchanged() -> None:
    """Household size, income and booleans are the answer, not the leak."""
    value = {"household_size": 4, "income": 3011.75, "pregnant": True, "spouse": None}
    cleaned, counts = redact_tree(value)
    assert cleaned == value
    assert not counts


def test_a_tuple_stays_a_tuple() -> None:
    """Turning one into a list would change a tool argument's type on the way
    into the tool, which is telemetry altering the call it observes."""
    cleaned, _ = redact_tree(("clean", "my name is Maria"))
    assert isinstance(cleaned, tuple)
    assert cleaned[1] == "my name is [redacted:name]"


def test_a_bare_string_is_a_valid_tree() -> None:
    """The completion hook calls this on a single text part."""
    cleaned, counts = redact_tree("Reach me at maria.g@example.com")
    assert cleaned == "Reach me at [redacted:email]"
    assert counts == {"email": 1}


def test_dictionary_keys_are_not_redacted() -> None:
    """Keys are schema, not content. Rewriting one would produce an envelope no
    consumer can read, and the value under it is where the identifier is."""
    cleaned, _ = redact_tree({"email": "maria.g@example.com"})
    assert list(cleaned) == ["email"]


def test_a_clean_tree_reports_nothing() -> None:
    """Both callers use an empty tally as "there was nothing to do" -- the plugin
    returns None so ADK keeps the original arguments, and the hook logs nothing."""
    _, counts = redact_tree({"county": "Fresno", "notes": ["ends January 31, 2026"]})
    assert not counts


def test_the_walk_stops_at_a_documented_depth() -> None:
    """A hostile or accidentally cyclic structure must not recurse forever. Past
    the limit the value is returned as-is: nothing this agent produces is that
    deep, and the alternative -- an exception on the model's completion path --
    is worse than an unwalked leaf."""
    leak = "my name is Maria"
    deep: object = leak
    for _ in range(MAX_DEPTH + 2):
        deep = {"next": deep}

    cleaned, counts = redact_tree(deep)

    assert not counts
    assert leak in str(cleaned)


def test_the_walk_reaches_the_depth_it_promises() -> None:
    leak = "my name is Maria"
    deep: object = leak
    for _ in range(MAX_DEPTH):
        deep = {"next": deep}

    _, counts = redact_tree(deep)

    assert counts == {"name": 1}
