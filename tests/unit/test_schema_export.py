"""The exported tool contract has to match the models it was exported from.

CI runs the same check, but a generated artefact that only CI verifies is one
somebody discovers is stale after pushing. This puts the failure in the test
run, where the fix -- ``make schemas`` -- is a second away.

The second test is the one that keeps the first honest: the export discovers
models by walking each module rather than reading a list, and a discovery rule
that quietly stops finding anything would leave the check passing over an empty
file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.export_schemas import MODULES, OUTPUT_DIR, _models, main


def test_the_committed_schemas_match_the_models() -> None:
    assert main(["--check"]) == 0, (
        "schemas/ is out of date with app/schemas. Run `make schemas` and "
        "commit the result -- the diff is a tool contract change and should be "
        "reviewed as one."
    )


@pytest.mark.parametrize("module_name", MODULES)
def test_every_module_exports_at_least_one_model(module_name: str) -> None:
    """Discovery, not a hand-maintained list -- so a rule that stopped matching
    would produce empty files rather than a failure."""
    assert _models(module_name), f"no Pydantic models discovered in {module_name}"


@pytest.mark.parametrize("module_name", MODULES)
def test_each_export_is_a_readable_json_object(module_name: str) -> None:
    path = Path(OUTPUT_DIR) / f"{module_name}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert set(document) == set(_models(module_name))
