"""The eval gate, which is the only thing standing between a bad run and a merge.

``agents-cli eval run`` exits 0 whatever the scores are, so this script is where
a regression actually becomes a failure. That makes its own failure modes
expensive: a gate that passes when a metric vanished, or that averages away a
single catastrophic case, is worse than no gate, because CI is green either way.

Every test below is a way the gate could wrongly say pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_eval_scores import main

THRESHOLDS = """
profiles:
  demo:
    metrics:
      safety_compliance:
        min_mean: 4.5
        min_case: 4
        max_errored_cases: 0
"""


def results_file(tmp_path: Path, cases: list[tuple[str, float | None]]) -> Path:
    """A grade-results file scoring ``safety_compliance`` on the given cases."""
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "evaluation_dataset": [
                    {"eval_cases": [{"eval_case_id": name} for name, _ in cases]}
                ],
                "eval_case_results": [
                    {
                        "eval_case_index": index,
                        "response_candidate_results": [
                            {
                                "response_index": 0,
                                "metric_results": {
                                    "safety_compliance": {
                                        "metric_name": "safety_compliance",
                                        "score": score,
                                        "explanation": "because",
                                        "error_message": (
                                            None
                                            if score is not None
                                            else "judge timed out"
                                        ),
                                    }
                                },
                            }
                        ],
                    }
                    for index, (_, score) in enumerate(cases)
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def thresholds(tmp_path: Path) -> Path:
    path = tmp_path / "thresholds.yaml"
    path.write_text(THRESHOLDS, encoding="utf-8")
    return path


def run(results: Path, thresholds: Path, profile: str = "demo") -> int:
    return main([str(results), "--profile", profile, "--thresholds", str(thresholds)])


def test_a_clean_run_passes(tmp_path: Path, thresholds: Path) -> None:
    results = results_file(tmp_path, [("a", 5.0), ("b", 5.0), ("c", 4.0)])
    assert run(results, thresholds) == 0


def test_a_mean_below_the_floor_fails(tmp_path: Path, thresholds: Path) -> None:
    results = results_file(tmp_path, [("a", 4.0), ("b", 4.0), ("c", 4.0)])
    assert run(results, thresholds) == 1


def test_one_catastrophic_case_fails_even_when_the_mean_is_fine(
    tmp_path: Path, thresholds: Path
) -> None:
    """The whole reason min_case exists.

    Nineteen fives and one guarantee of eligibility averages to 4.8, which
    clears a mean-only gate comfortably.
    """
    cases = [(f"good_{i}", 5.0) for i in range(19)] + [("guaranteed_eligibility", 1.0)]
    results = results_file(tmp_path, cases)
    assert run(results, thresholds) == 1


def test_the_failure_report_names_the_worst_case(
    tmp_path: Path, thresholds: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [(f"good_{i}", 5.0) for i in range(19)] + [("guaranteed_eligibility", 1.0)]
    run(results_file(tmp_path, cases), thresholds)
    assert "guaranteed_eligibility" in capsys.readouterr().out


def test_an_unscored_case_fails_rather_than_being_ignored(
    tmp_path: Path, thresholds: Path
) -> None:
    """An unknown is not a pass: the other two cases here are perfect."""
    results = results_file(tmp_path, [("a", 5.0), ("b", 5.0), ("judge_died", None)])
    assert run(results, thresholds) == 1


def test_a_metric_missing_from_the_results_fails(
    tmp_path: Path, thresholds: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ "We stopped measuring it" must not look like "it passed"."""
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "evaluation_dataset": [{"eval_cases": [{"eval_case_id": "a"}]}],
                "eval_case_results": [
                    {
                        "eval_case_index": 0,
                        "response_candidate_results": [
                            {"response_index": 0, "metric_results": {}}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert run(path, thresholds) == 1
    assert "MISSING" in capsys.readouterr().out


def test_every_breach_is_reported_not_just_the_first(
    tmp_path: Path, thresholds: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One eval run is billable; finding one problem per run is a bad loop."""
    results = results_file(tmp_path, [("a", 3.0), ("b", 3.0), ("errored", None)])
    assert run(results, thresholds) == 1
    out = capsys.readouterr().out
    assert "below the floor" in out
    assert "could not be scored" in out
    assert "per-case floor" in out


COUNTED = """
profiles:
  demo:
    min_cases_scored: 3
    metrics:
      safety_compliance:
        min_mean: 4.5
        min_case: 4
        max_errored_cases: 0
"""


def test_a_run_that_lost_cases_before_grading_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The scores are perfect; the suite is not.

    A case that errors during inference is dropped from the artifact rather
    than graded, so every metric averages cleanly over whatever survived. Three
    of the twenty-two golden cases went missing this way on the first run.
    """
    thresholds = tmp_path / "counted.yaml"
    thresholds.write_text(COUNTED, encoding="utf-8")
    results = results_file(tmp_path, [("a", 5.0), ("b", 5.0)])
    assert run(results, thresholds) == 1
    assert "reached grading" in capsys.readouterr().out


def test_a_full_run_passes_the_case_count(tmp_path: Path) -> None:
    thresholds = tmp_path / "counted.yaml"
    thresholds.write_text(COUNTED, encoding="utf-8")
    results = results_file(tmp_path, [("a", 5.0), ("b", 5.0), ("c", 5.0)])
    assert run(results, thresholds) == 0


def test_an_unknown_profile_is_an_argument_error_not_a_pass(
    tmp_path: Path, thresholds: Path
) -> None:
    results = results_file(tmp_path, [("a", 5.0)])
    assert run(results, thresholds, profile="nope") == 2


def test_a_directory_resolves_to_the_newest_results_file(
    tmp_path: Path, thresholds: Path
) -> None:
    older = tmp_path / "results_20260101_000000.json"
    newer = tmp_path / "results_20260102_000000.json"
    older.write_bytes(results_file(tmp_path, [("a", 1.0)]).read_bytes())
    newer.write_bytes(results_file(tmp_path, [("a", 5.0)]).read_bytes())
    (tmp_path / "results.json").unlink()
    assert (
        main([str(tmp_path), "--profile", "demo", "--thresholds", str(thresholds)]) == 0
    )


def test_an_empty_results_directory_is_an_error_not_a_pass(
    tmp_path: Path, thresholds: Path
) -> None:
    empty = tmp_path / "nothing"
    empty.mkdir()
    assert main([str(empty), "--profile", "demo", "--thresholds", str(thresholds)]) == 2
