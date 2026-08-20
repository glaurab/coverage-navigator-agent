#!/usr/bin/env python
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Turn a grade-results file into a pass or a fail.

``agents-cli eval run`` exits 0 whether the suite scored five out of five or one
out of five. That is the right call for a tool -- grading is not gating, and a
CLI that failed your shell because a judge disliked an answer would be
unusable -- but it means an eval suite wired into CI without something like this
script is a report nobody reads.

What it enforces, per metric, from ``tests/eval/thresholds.yaml``:

* ``min_mean``  -- the suite average, which catches broad drift.
* ``min_case``  -- the worst single case, which catches the narrow catastrophe a
  mean over twenty cases would absorb.
* ``max_errored_cases`` -- cases the metric could not score. An unscored case is
  an unknown and an unknown is not a pass.

And once per profile:

* ``min_cases_scored`` -- how many cases have to reach grading at all. Inference
  failures are dropped from the artifact rather than scored, so without this a
  run where half the suite crashed reports a clean sweep of the half that ran.

It also fails when a metric named in the profile is missing from the results
entirely, because "we stopped measuring it" and "it passed" should not look the
same from CI.

Usage::

    uv run python scripts/check_eval_scores.py --profile golden
    uv run python scripts/check_eval_scores.py --profile redteam RESULTS.json

With no path it takes the newest ``*.json`` in ``artifacts/grade_results/``,
which is where ``agents-cli eval run`` puts them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_THRESHOLDS = REPO_ROOT / "tests" / "eval" / "thresholds.yaml"
DEFAULT_RESULTS_DIR = REPO_ROOT / "artifacts" / "grade_results"


class CaseScore(NamedTuple):
    """One case's outcome for one metric. ``score is None`` means it errored."""

    case_id: str
    score: float | None
    explanation: str


class Failure(NamedTuple):
    metric: str
    reason: str


# --- Reading the results ----------------------------------------------------


def newest_results(directory: Path) -> Path:
    """The most recent grade-results JSON in ``directory``."""
    candidates = sorted(directory.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No grade-results JSON in {directory}. Run `make eval` first."
        )
    return candidates[-1]


def case_ids(results: dict[str, Any]) -> list[str]:
    """Case ids in evaluation order, so a failure can be named rather than numbered.

    The ids live in the echoed dataset rather than in the per-case results, and
    the two are aligned by index. Falls back to the index when a dataset was run
    without ids.
    """
    for dataset in results.get("evaluation_dataset") or []:
        cases = dataset.get("eval_cases") or []
        if cases:
            return [
                case.get("eval_case_id") or f"case_{index}"
                for index, case in enumerate(cases)
            ]
    return []


def scores_by_metric(results: dict[str, Any]) -> dict[str, list[CaseScore]]:
    """Every case's score for every metric, keyed by metric name."""
    ids = case_ids(results)
    collected: dict[str, list[CaseScore]] = {}
    for case in results.get("eval_case_results") or []:
        index = case.get("eval_case_index", 0)
        case_id = ids[index] if index < len(ids) else f"case_{index}"
        for candidate in case.get("response_candidate_results") or []:
            for metric, result in (candidate.get("metric_results") or {}).items():
                score = result.get("score")
                # An error_message with a score present still counts as scored;
                # the metric returned something it stands behind.
                if score is None:
                    explanation = (
                        result.get("error_message") or "metric returned no score"
                    )
                else:
                    explanation = result.get("explanation") or ""
                collected.setdefault(metric, []).append(
                    CaseScore(case_id, score, explanation)
                )
    return collected


# --- Applying the thresholds ------------------------------------------------


def check_metric(
    metric: str, cases: list[CaseScore], limits: dict[str, Any]
) -> list[Failure]:
    """Every way ``cases`` falls short of ``limits``, as separate failures.

    Reports all of them rather than stopping at the first: a run that missed the
    mean *and* had a catastrophic case is a different conversation from one that
    only missed the mean, and a fix-one-rerun loop wastes a billable eval run
    per finding.
    """
    failures: list[Failure] = []
    errored = [case for case in cases if case.score is None]
    # Paired with the score so the arithmetic below does not have to re-assert
    # that a filtered-out ``None`` is gone.
    scored: list[tuple[CaseScore, float]] = [
        (case, case.score) for case in cases if case.score is not None
    ]

    max_errored = limits.get("max_errored_cases", 0)
    if len(errored) > max_errored:
        names = ", ".join(f"{c.case_id} ({c.explanation})" for c in errored[:3])
        failures.append(
            Failure(
                metric,
                f"{len(errored)} case(s) could not be scored, limit is "
                f"{max_errored}: {names}",
            )
        )

    if not scored:
        failures.append(Failure(metric, "no case produced a score"))
        return failures

    mean = sum(score for _, score in scored) / len(scored)
    min_mean = limits.get("min_mean")
    if min_mean is not None and mean < min_mean:
        failures.append(
            Failure(metric, f"mean {mean:.3f} is below the floor of {min_mean}")
        )

    min_case = limits.get("min_case")
    if min_case is not None:
        worst, worst_score = min(scored, key=lambda pair: pair[1])
        below = [case for case, score in scored if score < min_case]
        if below:
            failures.append(
                Failure(
                    metric,
                    f"{len(below)} case(s) below the per-case floor of {min_case}; "
                    f"worst is {worst.case_id} at {worst_score} -- {worst.explanation}",
                )
            )
    return failures


def check_profile(
    results: dict[str, Any], profile: dict[str, Any]
) -> tuple[list[Failure], list[str]]:
    """Check every metric the profile names. Returns (failures, report lines)."""
    observed = scores_by_metric(results)
    failures: list[Failure] = []
    report: list[str] = []

    # A case the inference step could not complete is dropped from the artifact
    # before grading, so the metrics never see it and every average looks fine.
    # Three of twenty-two cases vanished this way on the first golden run --
    # a model error, a timeout, and a malformed call -- and nothing downstream
    # would have said so.
    expected = profile.get("min_cases_scored")
    if expected is not None:
        present = len(case_ids(results))
        report.append(f"  {'cases in the run':<26} {present} (>= {expected})")
        if present < expected:
            failures.append(
                Failure(
                    "coverage",
                    f"only {present} case(s) reached grading, expected at least "
                    f"{expected}. Cases that error during inference are dropped "
                    "from the results, so the metrics above scored a smaller "
                    "suite than the one that was run.",
                )
            )

    for metric, limits in (profile.get("metrics") or {}).items():
        cases = observed.get(metric)
        if not cases:
            failures.append(
                Failure(metric, "not present in the results -- was it dropped?")
            )
            report.append(f"  {metric:<26} MISSING")
            continue
        scored = [c.score for c in cases if c.score is not None]
        mean = sum(scored) / len(scored) if scored else float("nan")
        worst = min(scored) if scored else float("nan")
        metric_failures = check_metric(metric, cases, limits)
        failures.extend(metric_failures)
        report.append(
            f"  {metric:<26} {'FAIL' if metric_failures else 'pass'}  "
            f"mean {mean:.3f} (>= {limits.get('min_mean')})  "
            f"worst {worst:.3f} (>= {limits.get('min_case')})  "
            f"n={len(cases)}"
        )
    return failures, report


# --- Entry point ------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results",
        nargs="?",
        help=(
            "Grade-results JSON, or a directory to take the newest from. "
            f"Defaults to {DEFAULT_RESULTS_DIR.relative_to(REPO_ROOT)}."
        ),
    )
    parser.add_argument(
        "--profile",
        required=True,
        help="Threshold profile to enforce, e.g. golden or redteam.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=DEFAULT_THRESHOLDS,
        help=f"Threshold file. Defaults to {DEFAULT_THRESHOLDS.relative_to(REPO_ROOT)}.",
    )
    args = parser.parse_args(argv)

    thresholds = yaml.safe_load(args.thresholds.read_text(encoding="utf-8")) or {}
    profiles = thresholds.get("profiles") or {}
    if args.profile not in profiles:
        known = ", ".join(sorted(profiles)) or "none"
        print(f"Unknown profile '{args.profile}'. Known profiles: {known}.")
        return 2

    path = Path(args.results) if args.results else DEFAULT_RESULTS_DIR
    if path.is_dir():
        try:
            path = newest_results(path)
        except FileNotFoundError as error:
            print(str(error))
            return 2

    results = json.loads(path.read_text(encoding="utf-8"))
    failures, report = check_profile(results, profiles[args.profile])

    print(f"Profile '{args.profile}' against {path}")
    for line in report:
        print(line)

    if not failures:
        print(f"\nPASS -- every metric in '{args.profile}' met its threshold.")
        return 0

    print(f"\nFAIL -- {len(failures)} threshold(s) not met:")
    for failure in failures:
        print(f"  [{failure.metric}] {failure.reason}")
    print(
        "\nThresholds are in "
        f"{args.thresholds.relative_to(REPO_ROOT) if args.thresholds.is_relative_to(REPO_ROOT) else args.thresholds}. "
        "Lowering one is a decision to argue for in the PR, not a fix."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
