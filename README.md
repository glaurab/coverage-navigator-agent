# Coverage Navigator Agent

A health-coverage benefits screener for California, built on the
[Agent Development Kit](https://adk.dev/) and deployed to Vertex AI Agent
Engine.

A great many people are eligible for health coverage and financial assistance
they never claim. The blocker is rarely eligibility — it is that finding out requires
knowing which of three programs to look at, what counts as income, what
immigration status means for each one, and which of forty pages of official
guidance applies to your household. This agent has that conversation in plain
language, screens the household against **Medi-Cal**, **Covered California
premium subsidies** and **hospital charity care**, answers questions from cited
official sources, assembles an application package, and — only with the
person's explicit approval — queues it for a human navigator.

**It never files an application and never issues a determination.** Eligibility
is an agency's decision. The agent's job is to get someone to the front of that
queue with a complete package and an accurate expectation, and then to hand
them to a person.

---

## What is interesting about it

| | |
|---|---|
| **A pattern per stage** | Coordinator routing for the open-ended conversation, a `SequentialAgent` for the application package because those steps are a genuine dependency chain, a bounded `LoopAgent` for draft review because "good enough" is not knowable in advance. [Why, in detail](docs/architecture.md#why-a-pattern-per-stage). |
| **Deterministic work is in tools** | Poverty guidelines, program thresholds and the arithmetic live in code. A model that computes 138% of the FPL is right most of the time, which is the worst available reliability for a number that decides whether someone gets coverage. |
| **A human-in-the-loop gate that means it** | Submission suspends the invocation on a confirmation bound to a hash of the package, so approval applies to what the person actually saw. |
| **Redaction-first observability** | Spans carry lengths and counts, never content. The completion hook redacts transcripts *before* upload. Analytics group by an HMAC pseudonym, not a case number. |
| **Four safety layers** | A constitution, Model Armor, a constitutional judge scoped to user-facing agents, and tool-argument redaction — each catching what the others structurally cannot. |
| **Evals that can fail** | 22 household personas and 18 adversarial cases, scored on a deterministic trajectory metric and two judges. `eval run` exits 0 whatever the scores are, so a [gate script](scripts/check_eval_scores.py) parses them and CI fails on regression. [Why, in detail](docs/evaluation.md). |

The conversation contains income, immigration status, health conditions and a
case number, arriving as free text from someone with no reason to think about
where it goes. That constraint, more than anything else, is what shaped the
design.

## Layout

```
coverage-navigator-agent/
├── app/
│   ├── agent.py             # The tree, the plugin order, the App
│   ├── fast_api_app.py      # Server entry point
│   ├── config/              # Model tiers, instructions, state keys
│   ├── tools/               # Screening, intake, research, submission
│   ├── schemas/             # Pydantic tool contract → schemas/*.json
│   ├── data/                # FPL tables, program rules, corpus manifest
│   ├── safety/              # Model Armor, judge, PII redaction
│   ├── privacy/             # Redaction walker, pseudonymiser
│   ├── memory/              # Background writer, compaction
│   └── observability/       # Spans, structured logging, intent/outcome
├── deployment/terraform/    # single-project and cicd root modules
├── docs/                    # Architecture, evaluation, deployment runbook
├── schemas/                 # Exported tool contract, verified in CI
├── scripts/                 # Corpus builder, schema export, eval gate
└── tests/                   # unit · integration · eval · load
```

## Quick start

```bash
uv tool install google-agents-cli   # once
make env                            # local config from the .example templates
make install
make playground
```

Set your project ID in `.env`. Both `.env` and the Terraform `vars/env.tfvars`
files are gitignored — only their `.example` templates are committed, because a
project ID is the one piece of deployment configuration that should not be in a
public repository.

Locally the agent has no corpus, no Model Armor template and no Memory Bank.
All three are supported states rather than broken ones — it will hold a full
screening conversation, say plainly that it cannot reach its sources when asked
a research question, and remember nothing between sessions.

## Commands

| Command | Does |
|---|---|
| `make help` | List every target |
| `make playground` | Local ADK web UI, auto-reloading |
| `make test` / `make test-unit` | Tests; unit needs no credentials |
| `make lint` | ruff, ty, codespell, and the schema export check |
| `make schemas` | Regenerate `schemas/*.json` from the Pydantic models |
| `make secrets` | The same secret scan CI runs, over the full git history |
| `make corpus` | Fetch the public source documents into `artifacts/` |
| `make eval` | Both eval suites, each followed by its threshold gate |
| `make eval-gate PROFILE=…` | Re-check the newest grade results, no model calls |
| `make tf-validate` | fmt-check and validate both Terraform root modules |
| `make infra` | Create the project infrastructure (billable) |
| `make env-infra` | Write the resource names Terraform chose into `.env` |
| `make deploy` | Deploy to Agent Runtime |

## Evaluating

```bash
make eval          # golden (22 households) + redteam (18 attacks), then the gate
```

Both suites run against a live model, so they gate `main` rather than every PR;
the unit tests that pin the metrics, the datasets and the gate run on every PR
and need no credentials. **[docs/evaluation.md](docs/evaluation.md)** explains
the three metrics, why one of them has no model in it, and the defect the
safety judge found on its first run.

## Deploying

Order matters, and getting it wrong produces a *running* agent that is quietly
wrong rather than an error. The full runbook is in
**[docs/deployment.md](docs/deployment.md)**; the short form is infrastructure
first, then the corpus, then the deploy.

## Contributing

Conventions that are load-bearing rather than stylistic — tool naming, the
no-tool-raises contract, the privacy rules — are in
**[CONTRIBUTING.md](CONTRIBUTING.md)**.

`AGENTS.md` is the guide for AI-assisted development in this repository.

## Interoperability

The agent speaks the [A2A protocol](https://a2a-protocol.org/) and can be
exercised with the [A2A Inspector](https://github.com/a2aproject/a2a-inspector).

## Disclaimer

This code is provided "as-is" as a demonstration only to illustrate a potential
solution. The code does not constitute a Google product or service of any kind,
and Google offers no support, warranties, or liability of any kind with its
regard. Whoever chooses to use this code accepts all responsibility related to
it, including for its implementation, use, and ongoing maintenance. For the
avoidance of doubt, this code is not eligible for the Google Open Source
Software Vulnerability Rewards Program.

---

Generated with `agents-cli` 1.4.0. Licensed under Apache 2.0.
