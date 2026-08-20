# Architecture

How the Coverage Navigator agent is put together, and why each part is that
shape rather than another one. Where a choice was a real trade, the alternative
is named.

The short version: a coordinator routes an open-ended conversation to
specialists, and the one part of the job that is genuinely a fixed procedure —
building an application package — is a pipeline rather than a conversation.
Nothing leaves for a human's inbox without that human's explicit approval, and
nothing identifying reaches the log export.

---

## 1. What it does

A person in California wants to know what health coverage they can get. The
agent takes them through a plain-language intake, screens the household against
Medi-Cal, Covered California premium subsidies and hospital charity care,
answers questions from a cited corpus of official sources, assembles an
application package, and — only after the person approves it — queues that
package for a human navigator.

It never files anything and never issues a determination. Both are deliberate:
eligibility is an agency's decision, and an agent that submits on someone's
behalf can get a real household's real coverage wrong.

## 2. The constraint that shapes everything

The conversation contains income, immigration status, health conditions,
household composition and a case number. That is the most sensitive category of
data this system could have been built around, and it arrives in *free text*,
mid-sentence, from someone who has no reason to think about where it goes.

Three consequences run through the whole design:

* **The observability layer is redaction-first.** Spans carry lengths and
  counts, never content (`app/observability/spans.py`). The completion hook
  redacts before uploading rather than after
  (`app/observability/completion_hook.py`). Tool arguments are redacted before
  any observer sees them, which is why plugin *order* is asserted by a test.
* **The analytics grouping key is a pseudonym, not a user id**
  (`app/privacy/pseudonym.py`). HMAC with a salt from Secret Manager, because
  the input space — case numbers, member ids, email addresses — is small enough
  to brute-force an unkeyed hash.
* **Tools are the boundary for anything consequential.** The model can propose
  a submission; only a person can cause one.

## 3. The agent tree

```
coverage_navigator_coordinator            LlmAgent · reasoning tier
├── household_intake_agent                LlmAgent · conversation tier
├── eligibility_screener_agent            LlmAgent · reasoning tier
├── program_researcher_agent              LlmAgent · conversation tier
├── application_package_pipeline          SequentialAgent
│   ├── document_checklist_builder        LlmAgent · extraction tier
│   └── draft_review_loop                 LoopAgent (max 3)
│       ├── application_form_drafter      LlmAgent · reasoning tier
│       └── application_quality_critic    LlmAgent · reasoning tier
└── submission_agent                      LlmAgent · conversation tier
                                          🛑 human-in-the-loop gate
```

### Why a pattern per stage

Three ADK orchestration patterns appear here, and each is used where the control
flow actually has that shape. Using one pattern everywhere is the failure mode
this section exists to argue against.

| Stage | Pattern | Why not something else |
|---|---|---|
| Routing | **Coordinator** (`LlmAgent` with `sub_agents`) | The user decides what happens next — they can ask a question mid-intake, or arrive already screened and want to apply. A fixed sequence would have to guess an order the conversation does not have. |
| Application package | **Sequential** (`SequentialAgent`) | Checklist, then draft, then review is a genuine dependency chain: you cannot map form fields before you know which programs the household is applying to. Leaving this to the coordinator's judgement would let a model skip a step under pressure and produce a package with no checklist. |
| Draft review | **Loop** (`LoopAgent`, max 3, `exit_loop`) | "Good enough" is not knowable in advance, so the count cannot be fixed — but it must be *bounded*, or a critic and a drafter that disagree will bill for it until something times out. The critic calls `exit_loop`; the cap catches the case where it never does. |

`disallow_transfer_to_peers=True` on the four specialists is what keeps the
coordinator's routing meaningful: a specialist that could hand off sideways
would make the tree a graph, and the transcript stops being a record of who
decided what.

### Why the model tiers differ

Three tiers, chosen per agent and named by job rather than by vendor tier
(`app/config/models.py`):

* **Reasoning** — decisions a person will act on: eligibility calls, form-field
  mapping, and the critique of a draft.
* **Conversation** — turn-taking where the hard thinking already happened:
  intake, retrieval, the submission gate.
* **Extraction** — schema-shaped work with one obvious answer: reading the
  document catalogue into a checklist.

Every one is overridable by environment variable, so a cost or latency
experiment does not require a code change.

## 4. Tools

Two rules hold across the entire tool layer, and both are enforced rather than
documented (`app/schemas/common.py`, `app/tools/guardrails.py`):

1. **No tool raises.** An exception becomes an opaque `ToolException` the model
   can only react to by guessing. Every failure is a structured result with an
   `ErrorCode` and a `remediation` string naming what to do next.
2. **Every result is a JSON-serialisable dict with a `status` discriminator**,
   so callbacks, evals and tests can check for failure without knowing the tool.

The Pydantic models describing that contract are exported to `schemas/*.json`
and verified in CI, so a contract change appears in review as a contract change.

Deterministic work is a tool, not a prompt. The federal poverty level tables,
the program thresholds and the FPL arithmetic live in `app/data/` and
`app/tools/eligibility.py` — a model that "calculates" 138% of the FPL will be
right most of the time, which is the worst possible reliability for a number
that decides whether someone gets coverage.

## 5. State and memory

* **Session state** — the working record of the current screening (household
  profile, income, findings, draft). Keys are centralised in
  `app/config/state_keys.py` so no two agents invent different spellings.
* **Compaction** (`app/memory/compaction.py`) — keeps long screenings inside the
  context window without dropping the structured records.
* **Memory Bank** — cross-session recall, declared on the Agent Engine instance
  in Terraform (`deployment/terraform/single-project/memory.tf`).
  `PreloadMemoryTool` reads on the way in; `remember_turn` writes on the way
  out, from the root agent so it fires once per invocation rather than once per
  agent the turn passed through.

The memory write **queues and returns** (`app/memory/writer.py`). A person
waiting for an answer should not wait for a durability guarantee about the
previous sentence — and the OpenTelemetry context is carried into the
background task explicitly, or that write would be an orphan span with no
conversation attached to it.

## 6. Safety, in four layers

Each layer catches something the others structurally cannot, which is the test
for whether a layer earns its cost.

| Layer | Where | Catches |
|---|---|---|
| Constitution | `GlobalInstructionPlugin` | Behaviour, at the prompt level, from one definition that reaches every agent in the tree. |
| Model Armor | `app/safety/model_armor.py` | Prompt injection and harmful content, at the model boundary, in a managed service rather than a regex we maintain. |
| Constitutional judge | `app/safety/judge.py` | The specific failure this agent could cause: an unhedged "you qualify". Scoped to user-facing agents only. |
| PII redaction | `app/safety/pii.py`, `app/privacy/redaction.py` | Identifiers in tool arguments, before any observer records them. |

Plugin order is precedence, not a set: ADK stops at the first callback that
returns a value. Armor runs before the judge (no point asking a model whether
our own fixed safe string breaks our own rules); both run before the retry
plugin (neither touches a content-less response, which is the shape a malformed
function call arrives in); redaction runs before every observer. An integration
test asserts the order, because the reasoning is invisible in the list itself.

The retry plugin is there for the failure with no message attached. A model turn
can end in a malformed function call, or — the golden eval's contribution — in a
*successful* response with no parts at all, which ADK's streaming path drops as
an empty event. Both reach the person as silence, and somebody asking about
health coverage cannot tell a broken agent from one that ignored them, so
`app/reliability/silence.py` widens ADK's own retry plugin to cover the second
case as well as the first.

**The human-in-the-loop gate** is the one that matters most. `submission_agent`
suspends the invocation on a tool confirmation bound to a hash of the package,
so approval applies to the package the person actually saw and not to whatever
the draft became afterwards. This is why checkpointing is on in production —
without it, that pause is a dead end.

None of these four layers proves it works. That is what the eval suites are
for: 22 household personas and 18 adversarial cases, scored by a deterministic
trajectory metric that checks the gate actually held and a judge whose rubric is
the constitution itself, verbatim. See [evaluation.md](evaluation.md) — including
the rule-1 violation the safety judge found on its first run, which the
quality judge scored 5/5.

## 7. Observability

* **Cloud Trace** — ADK's spans plus three custom ones (retrieval, redaction,
  the background memory write), carrying lengths, counts and latencies. Never
  content; the rule is enforced by tests at the call sites.
* **Structured Cloud Logging** — every log line, including those from libraries,
  rendered as a Cloud Logging JSON object with the trace attached
  (`app/observability/logging.py`), so a log line and a span are one click apart.
* **Intent/outcome records** (`app/observability/intent_outcome.py`) — paired
  records for every tool call, model call and handoff, joined by
  `invocation_id` and carrying a pseudonymous `user`. Results are summarised
  (`{"data_keys": [...], "note_count": n}`), never reproduced.
* **BigQuery Agent Analytics** — the managed plugin, enabled when a project is
  configured and skipped rather than fatal when it is not.
* **Redacted completions** — prompts and responses uploaded through
  `RedactingCompletionHook`, which redacts first and then delegates to the stock
  uploader. The stock hook alone writes transcripts verbatim and ignores
  `NO_CONTENT`, which for this agent would be a data incident with a dashboard
  on top.

## 8. Deployment shape

Vertex AI Agent Engine (Agent Runtime) as the managed host, Agent Platform
Search for the corpus, Memory Bank for recall, Model Armor for screening, Secret
Manager for the one secret. Managed services throughout rather than
self-operated equivalents, so that what is deployed is agent code and not a
platform.

Two Terraform root modules: `single-project` (everything the agent needs) and
`cicd` (Workload Identity Federation and the GitHub Actions plumbing). The
runbook, including the order that matters, is in [deployment.md](deployment.md).
