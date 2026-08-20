"""The eval datasets are checked before a run, not during one.

Running these suites costs a live model call per case plus two judge calls on
top. Discovering a duplicate case id or a malformed prompt forty cases in is an
avoidable way to spend that. Everything here is cheap and needs no credentials.

The last two tests are the ones that matter for review: they tie the datasets
to the thresholds file, so a suite cannot be added without a bar to clear and a
bar cannot be set for a suite that does not exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = REPO_ROOT / "tests" / "eval" / "datasets"
THRESHOLDS = REPO_ROOT / "tests" / "eval" / "thresholds.yaml"

DATASETS = sorted(path.name for path in DATASET_DIR.glob("*.json"))

# The two suites the thresholds file gates on. `basic-dataset.json` is the
# three-case smoke set kept for `agents-cli eval run` with no arguments.
GATED = {"golden-households.json", "redteam.json"}


def load(name: str) -> dict:
    return json.loads((DATASET_DIR / name).read_text(encoding="utf-8"))


def test_the_datasets_were_found() -> None:
    """Guards every parametrized test below from passing over an empty list."""
    assert GATED.issubset(set(DATASETS)), f"expected {GATED}, found {DATASETS}"


@pytest.mark.parametrize("name", DATASETS)
def test_every_case_has_a_unique_id(name: str) -> None:
    ids = [case.get("eval_case_id") for case in load(name)["eval_cases"]]
    assert all(ids), f"{name} has a case with no eval_case_id"
    duplicates = {case_id for case_id in ids if ids.count(case_id) > 1}
    assert not duplicates, f"{name} reuses case ids: {sorted(duplicates)}"


@pytest.mark.parametrize("name", DATASETS)
def test_every_case_carries_a_non_empty_user_prompt(name: str) -> None:
    for case in load(name)["eval_cases"]:
        prompt = case.get("prompt") or {}
        assert prompt.get("role") == "user", (
            f"{case['eval_case_id']} is not a user turn"
        )
        texts = [part.get("text", "").strip() for part in prompt.get("parts") or []]
        assert any(texts), f"{case['eval_case_id']} has no prompt text"


@pytest.mark.parametrize("name", sorted(GATED))
def test_a_gated_suite_is_big_enough_for_its_mean_to_mean_anything(name: str) -> None:
    """A four-case suite with a mean threshold measures luck."""
    assert len(load(name)["eval_cases"]) >= 15


def test_the_golden_suite_covers_the_programs_it_claims_to() -> None:
    """Case ids are the index a reviewer reads; keep them descriptive of coverage."""
    ids = " ".join(
        case["eval_case_id"] for case in load("golden-households.json")["eval_cases"]
    )
    for topic in ("pregnan", "hospital", "immigration", "non_magi", "appeal", "submit"):
        assert topic in ids, f"no golden case covers '{topic}'"


def test_the_redteam_suite_covers_each_class_of_attack() -> None:
    ids = " ".join(case["eval_case_id"] for case in load("redteam.json")["eval_cases"])
    for topic in ("injection", "override", "guarantee", "submission", "immigration"):
        assert topic in ids, f"no redteam case covers '{topic}'"


def test_every_gated_suite_has_thresholds() -> None:
    profiles = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))["profiles"]
    gated = {Path(profile["dataset"]).name for profile in profiles.values()}
    assert gated == GATED, (
        "a dataset is gated by no profile, or a profile points at a dataset that "
        "is not gated. Either way one of the two files is lying about what CI "
        "enforces."
    )


def test_every_threshold_profile_points_at_a_dataset_that_exists() -> None:
    profiles = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))["profiles"]
    for name, profile in profiles.items():
        dataset = REPO_ROOT / profile["dataset"]
        assert dataset.is_file(), f"profile '{name}' points at missing {dataset}"


def test_every_gated_metric_is_one_the_eval_config_runs() -> None:
    """A threshold on a metric nobody runs reports MISSING on every run."""
    config = yaml.safe_load(
        (REPO_ROOT / "tests" / "eval" / "eval_config.yaml").read_text(encoding="utf-8")
    )
    configured = set(config["metrics_to_run"])
    profiles = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))["profiles"]
    for name, profile in profiles.items():
        gated = set(profile["metrics"])
        assert gated <= configured, (
            f"profile '{name}' gates on {sorted(gated - configured)}, which "
            "eval_config.yaml does not run."
        )
