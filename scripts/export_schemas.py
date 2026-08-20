"""Export the tool contract in :mod:`app.schemas` as JSON Schema.

    uv run python scripts/export_schemas.py            # write schemas/
    uv run python scripts/export_schemas.py --check    # fail if stale (CI)

Why this exists. The Pydantic models are the contract between the tool layer
and everything that reads a tool result -- the model, the callbacks, the eval
graders, and any future caller on the other side of A2A. That contract is
currently only legible by reading Python, which means a change to it is only
visible to whoever reviews the diff of the file it lives in. Exporting it makes
a contract change show up as a contract change: a renamed field or a widened
enum appears in ``schemas/`` as a line somebody has to approve.

Two decisions worth stating:

* **Discovered, not listed.** The models are found by walking each module
  rather than named in an array here. A hand-maintained list silently stops
  covering the model somebody added last week, which is exactly the model whose
  contract nobody has reviewed.
* **Checked in and verified in CI.** The export is committed and
  ``--check`` re-runs it in the pipeline. A generated artefact that is not
  verified drifts, and a stale schema is worse than no schema because it is
  believed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

# Every module in app/schemas that describes part of the tool contract.
MODULES = ("application", "common", "eligibility", "household", "research")

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "schemas"


def _models(module_name: str) -> dict[str, type[BaseModel]]:
    """The Pydantic models a module defines, in declaration order.

    Args:
        module_name: Module under ``app.schemas``, e.g. ``"common"``.

    Returns:
        Model name to model class, excluding anything merely imported -- a
        model re-exported from another module belongs to that module's file,
        not to two of them.
    """
    module = importlib.import_module(f"app.schemas.{module_name}")
    return {
        name: value
        for name, value in vars(module).items()
        if isinstance(value, type)
        and issubclass(value, BaseModel)
        and value is not BaseModel
        and value.__module__ == module.__name__
    }


def _document(module_name: str) -> str:
    """Render one module's models as a single deterministic JSON document.

    Sorted keys and a trailing newline, so the file only changes when the
    contract does -- a diff caused by dictionary ordering trains reviewers to
    skim these files, which defeats the point of having them.
    """
    schemas: dict[str, Any] = {
        name: model.model_json_schema() for name, model in _models(module_name).items()
    }
    return json.dumps(schemas, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the committed schemas differ from the models.",
    )
    args = parser.parse_args(argv)

    OUTPUT_DIR.mkdir(exist_ok=True)
    stale: list[str] = []

    for module_name in MODULES:
        rendered = _document(module_name)
        path = OUTPUT_DIR / f"{module_name}.json"

        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            if current != rendered:
                stale.append(str(path.relative_to(OUTPUT_DIR.parent)))
            continue

        path.write_text(rendered, encoding="utf-8")
        print(f"wrote {path.relative_to(OUTPUT_DIR.parent)}")

    if stale:
        print(
            "The exported schemas no longer match app/schemas:\n  "
            + "\n  ".join(stale)
            + "\n\nRun `make schemas` and commit the result. If the change is "
            "unexpected, it is a tool contract change and belongs in the PR "
            "description.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
