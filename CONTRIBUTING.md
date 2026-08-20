# Contributing

Conventions that are load-bearing rather than stylistic. Each one below exists
because breaking it produces a failure that is hard to see: a model that picks
the wrong tool, a log export with a case number in it, a schema nobody reviewed.

For how the system is put together, see [docs/architecture.md](docs/architecture.md).
For how it gets deployed, see [docs/deployment.md](docs/deployment.md).

---

## Getting set up

```bash
make env       # local config from the .example templates
make install
make hooks     # pre-commit, including the secret scan
make test-unit # no cloud credentials needed
```

Before opening a PR:

```bash
make lint      # ruff, ty, codespell, and the schema export check
make test
make tf-validate
```

CI runs the same commands. If they disagree, that is a bug in this file.

---

## Tools

### Naming

**`verb_object_qualifier`, spelled out, from the model's point of view.**

```
record_household_profile
calculate_federal_poverty_level_percentage
screen_medicaid_eligibility_for_household
search_benefit_program_corpus
submit_benefit_application_package
escalate_to_human_navigator
```

Not `get_fpl`, not `check_eligibility`, not `search`. The tool name is a prompt:
it is what the model reads when deciding between a dozen tools with overlapping
subject matter, and an abbreviation it has to expand is a chance to expand it
wrong. `screen_medicaid_eligibility_for_household` and
`screen_aca_premium_subsidy_eligibility` are hard to confuse; `check1` and
`check2` are not.

Three rules follow from that:

* **The verb says what happens to the world.** `record_*` writes to state,
  `calculate_*` and `screen_*` are pure, `submit_*` and `escalate_*` involve a
  human. A model choosing between them can tell which ones are safe to try.
* **No abbreviations, even long ones.** `federal_poverty_level`, not `fpl`,
  even though the code constant is `FPL`.
* **The name matches the docstring's first line.** The docstring is the tool
  description the model actually receives; a name and a description that
  disagree is a coin flip.

### Contract

Two rules hold for every tool. They are enforced by `@guided_tool` and by tests,
not by review:

1. **No tool raises.** An exception becomes an opaque `ToolException` the model
   can only respond to by guessing. Return a structured failure — an `ErrorCode`
   and a `remediation` string naming the next action.
2. **Every result is a JSON-serialisable dict with a `status` field.** Callbacks,
   evals and tests check `result["status"] == "error"` without knowing the tool.

Adding an `ErrorCode` means adding a recovery strategy the agent's instructions
describe. If there is nothing new for the agent to *do*, reuse an existing code.

### Deterministic work belongs in a tool

If the answer is a lookup or an arithmetic result — poverty thresholds, program
limits, percentage calculations — it goes in `app/data/` and a tool reads it. A
model that computes 138% of the federal poverty level will be right most of the
time, which is the worst available reliability for a number that decides whether
a household gets coverage.

### Changing a schema

`app/schemas/*.py` is the contract between the tool layer and everything that
reads a tool result. After changing a model:

```bash
make schemas   # regenerates schemas/*.json
```

Commit the result. CI fails if it is stale. The point is that a renamed field
shows up in review as a renamed field, rather than being visible only to whoever
reads the Python diff closely.

---

## Privacy rules

These are the ones to be careful about, because breaking them produces no error
at all.

* **Nothing identifying goes in a span attribute.** Lengths, counts, statuses,
  latencies, error codes. Never a question, an answer, a passage or an
  argument value. Tests at the call sites assert this — they are not decoration.
* **A user id never reaches an analytics record.** Use
  `app.privacy.pseudonymise`. The raw id may be a case number or an email
  address; the pseudonym is HMAC-keyed with a salt from Secret Manager, because
  the input space is small enough to brute-force an unkeyed hash.
* **Anything that observes tool arguments runs behind the redactor.** ADK's
  plugin list is a precedence order, so this is a matter of position. There is
  an integration test asserting the order; if you add an observer plugin, add it
  to that assertion.
* **New telemetry that carries free text redacts first.** `redact_tree` walks
  arbitrary structures for this.

Never commit a real Google Cloud project ID, a real case number, or a real
person's details — including in test fixtures. The fixtures use invented
identities on purpose, and one unit test asserts that the pseudonym of a test
user does not contain the test user's id.

---

## Plugins

`app/agent.py`'s `plugins=[...]` is an **order**, not a set: ADK's plugin manager
stops at the first callback that returns a value. The reasoning for the current
order is in the comment above it, and asserted in
`tests/integration/test_agent.py`. Adding a plugin means deciding where in that
order it belongs and saying why, in both places.

---

## Tests

* Unit tests need no credentials and must stay that way — they are the check
  that runs on every save.
* A test name is a sentence about behaviour:
  `test_the_identifier_does_not_survive_into_the_key`, not `test_pseudonym_2`.
  When one fails in CI, the name should be enough to know what broke.
* A test that pins a *deliberate* choice should say in its docstring that the
  choice was deliberate and what the alternative was. Several here exist to stop
  a future reader from "fixing" something on purpose.
* `pytest-asyncio` is not in auto mode. Async tests need `@pytest.mark.asyncio`
  individually; a module-level `pytestmark` warns on every sync test in the file.

---

## Evals

Full reasoning in [docs/evaluation.md](docs/evaluation.md). Six rules that
catch people out:

* **Run evals through `make`, not `agents-cli eval run` directly.** The targets
  set `CNAV_RESUMABLE=false` and `CNAV_MEMORY=off`, and both are required. The
  first keeps the harness off the checkpointing path it cannot resume; the
  second stops recall, because agents-cli sends every case as the same
  `user_id` and one case's household is otherwise recalled into the next. A run
  without them produces plausible traces and misleading scores rather than an
  error.

* **A metric file is executed, not imported.** `agents-cli` `exec`s each
  `custom_function_file` into an empty namespace, so a file in `tests/eval/`
  cannot import `app`, cannot import a sibling metric, and cannot use
  `__file__`. Anything a metric needs from the agent — the tool roster, the
  constitution — has to be duplicated into the file, with a unit test asserting
  the copy still matches the original. The duplication is forced; the test is
  what makes it safe.
* **A question with one right answer does not go to a judge.** If it can be
  decided by walking the trace, it belongs in `trajectory_invariants.py`. A
  judge that is wrong one time in fifty is fine for "was this clear" and
  useless for "was submission confirmed".
* **Adding a case means running `pytest tests/unit/test_eval_datasets.py`.** It
  checks ids, prompts, suite size, and that every gated metric is one the
  config runs. Free, instant, and it saves finding a typo forty model calls in.
* **Grade the whole turn, not the last message.** A specialist answers and the
  coordinator closes; the trace records only the closing line as the response.
  Every metric here rebuilds the visible transcript first, and a new one that
  reads `instance["response"]` alone will score a complete answer as an empty
  one.
* **Lowering a threshold is a decision, not a fix.** `tests/eval/thresholds.yaml`
  is the committed bar. Raising one is a normal PR; lowering one needs an
  argument in the description for why the new behaviour is acceptable.

---

## Commits and PRs

* Conventional-ish subject lines; the body explains *why*, since the diff already
  shows what.
* One concern per PR. A PR that changes a tool contract and refactors the
  telemetry gets reviewed as neither.
* If a PR changes anything under `deployment/terraform/`, say in the description
  what a `terraform plan` shows. Reviewers cannot run it.
* Never commit a generated corpus. `artifacts/` is gitignored, and
  `make corpus` reproduces it.
