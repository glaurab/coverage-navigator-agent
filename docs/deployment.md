# Deployment runbook

The order below is not arbitrary. Three of the steps create something a later
step assumes exists, and in each case getting it wrong produces a *running*
agent that is quietly wrong rather than an error — which is the failure mode
worth writing a runbook to avoid.

Everything here targets one Google Cloud project. The project ID is never in
this repository: it lives in your shell, in the gitignored `.env`, in the
gitignored `vars/env.tfvars`, and in GitHub repository variables.

---

## Prerequisites

| Tool | Why |
|---|---|
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Dependency management; every Python command below goes through it |
| `google-agents-cli` | `uv tool install google-agents-cli` |
| [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) | Authentication and the corpus upload |
| [Terraform](https://developer.hashicorp.com/terraform/downloads) ≥ 1.13 | Infrastructure |
| Docker | Only for `make secrets`, the local secret scan |

```bash
gcloud auth login
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=<your-project-id>
```

The project needs billing enabled. Everything below creates billable resources.

---

## Step 0 — Local configuration

```bash
make env       # copies .env and vars/env.tfvars from their .example templates
make install   # uv sync
make hooks     # pre-commit, including the secret scan
```

Then set your project ID in both `.env` and
`deployment/terraform/single-project/vars/env.tfvars`. Both files are
gitignored; only the `.example` templates are committed.

Check the agent runs before involving any cloud resources:

```bash
make test-unit
make playground
```

Locally the agent has no corpus, no Model Armor template and no Memory Bank.
All three are supported states, not broken ones: the researcher says it cannot
reach its sources, screening runs unscreened after one warning at startup, and
the agent remembers nothing between sessions. It will still hold a screening
conversation end to end.

---

## Step 1 — Infrastructure

```bash
make infra     # agents-cli infra single-project --project $PROJECT_ID --apply
```

Or, running Terraform directly:

```bash
terraform -chdir=deployment/terraform/single-project init
terraform -chdir=deployment/terraform/single-project apply -var-file=vars/env.tfvars
```

This creates:

* the Agent Engine instance, with Memory Bank configured on it;
* an Agent Platform Search data store, search app and the bucket the corpus is
  staged into;
* the Model Armor template the safety plugin screens against;
* the BigQuery dataset, connection and logs bucket the telemetry writes to;
* a Secret Manager secret holding the pseudonymisation salt, and a
  `secretAccessor` binding scoped to that one secret;
* the application service account and its roles.

> **Do this before the first `agents-cli deploy`.** A deploy against a project
> with no infrastructure succeeds: Agent Engine creates an instance with none of
> the environment variables above, so the agent starts, answers, and tells every
> caller it cannot reach its sources — while writing analytics under unstable
> pseudonyms. Nothing errors. Terraform first.

The apply takes roughly fifteen minutes into an empty project, most of it the
Agent Engine instance and the search app. It is safe to re-run: it was written
against a project where the APIs had never been enabled, which is where the
lazily created service agents bite, and each of those is now an explicit
dependency rather than a race.

### About the salt

Terraform generates the salt, stores it as a Secret Manager version, and passes
the *resource name* of that version to the agent as
`CNAV_PSEUDONYM_SALT_SECRET`. The value itself never appears in the deployment
spec, the container image or a `gcloud ... describe` — the agent reads it at
startup through the service account's binding.

The version is pinned, not `latest`. Rotating the salt rotates every pseudonym,
so analytics from before the rotation stop joining to analytics after it. That
is what a rotation means here, and it should be a decision somebody makes rather
than something an apply does. To rotate deliberately:

```bash
terraform -chdir=deployment/terraform/single-project taint random_password.pseudonym_salt
terraform -chdir=deployment/terraform/single-project apply -var-file=vars/env.tfvars
```

---

## Step 2 — Corpus

The search data store exists but is empty. Everything the researcher cites comes
from it, so until this runs, every research answer is `CORPUS_UNAVAILABLE`.

```bash
make corpus         # fetch the public sources into artifacts/ — no cloud access
make corpus-ingest  # upload to the bucket and trigger ingestion
```

`make corpus` is all-or-nothing by design: one failed source is a non-zero exit
and no upload, because a *partial* corpus is the dangerous outcome — the agent
still answers, still cites, and simply never surfaces whatever failed to
download.

Ingestion is asynchronous. Give it a few minutes, then confirm the index is
actually serving before deploying anything that depends on it:

```bash
make env-infra    # writes the search, Model Armor and salt resource names into .env
make playground   # ask a program question and check the citations are real
```

`make env-infra` exists because three of the local settings are resource names
Terraform chooses, and an unset `CNAV_` variable is a supported state rather
than an error. Copy one of them wrong, or forget it, and the playground runs
happily with no corpus, no prompt screening and an unstable salt — which looks
exactly like a working local run. The target is idempotent; re-run it after any
apply that could have replaced a resource.

---

## Step 3 — Evaluate

```bash
make eval        # golden (22 households) + redteam (18 attacks), each gated
```

`CNAV_RESUMABLE=false` and `CNAV_MEMORY=off` are set by the target and are
required, not optional. Resumability emits checkpoint events with no content,
and `agents-cli` 1.4.0 treats any content-less event as fatal, so every case
fails before it is graded. Recall is worse than fatal: the runner sends every
case as one hard-coded user id, so a case gets screened against the previous
case's household and scores well for it. Both are off only for the duration of
an eval run.

`agents-cli eval run` exits 0 whether the scores are good or terrible, so each
suite is followed by `scripts/check_eval_scores.py`, which enforces the
committed thresholds in `tests/eval/thresholds.yaml` and is what actually
fails. Full reasoning — the three metrics, the invariants, the severity
table — is in **[evaluation.md](evaluation.md)**.

This step calls a live model roughly 40 times plus 80 judge calls. To re-check
a run you already paid for:

```bash
make eval-gate PROFILE=golden
```

---

## Step 4 — Deploy

```bash
make test        # unit and integration
make lint
make deploy      # agents-cli deploy --project $PROJECT_ID --region us-central1
```

Terraform ignores changes to `spec.source_code_spec` and
`spec.deployment_spec`, so the deploy overwrites the placeholder source without
Terraform reverting it on the next apply. That is deliberate: Terraform owns the
resource's existence and configuration, the deploy owns its code.

Verify:

```bash
terraform -chdir=deployment/terraform/single-project output -raw agent_runtime_resource_name
```

Then exercise a real screening against the deployed instance and check that the
trace appears in Cloud Trace with the custom retrieval span on it.

---

## Step 5 — CI/CD (optional)

```bash
agents-cli infra cicd
```

Creates the Workload Identity Federation pool and provider, the CI/CD service
account, and the GitHub repository variables the workflows read. No service
account keys are created anywhere — GitHub Actions authenticates by federated
identity, so there is no long-lived credential to leak or rotate.

The `cicd` module cannot reference resources in the `single-project` module's
state, so the corpus, the Model Armor template and the salt secret are passed in
per environment. Fill them into `deployment/terraform/cicd/vars/env.tfvars` from
the `single-project` outputs, and grant `secretmanager.secretAccessor` on the
salt version to the service accounts that module creates. Leaving them empty is
supported and each absence is documented in `cicd/variables.tf` — but a staging
deploy with no salt writes analytics nobody can join.

Pipeline shape:

| Workflow | Trigger | Does |
|---|---|---|
| `pr_checks.yaml` | PR to `main` | Secret scan (full history), lint and schema check, Terraform fmt/validate on both modules, unit and integration tests |
| `staging.yaml` | Push to `main` | Deploys to staging, runs a load test, then calls the production workflow |
| `deploy-to-prod.yaml` | Called, or manual | Deploys to production, gated on the `production` GitHub environment |

Add a **required reviewer** protection rule to the `production` environment in
the repository settings. Terraform creates the environment; only GitHub can add
the approval rule, and without it the "gate" is a label.

---

## Teardown

```bash
terraform -chdir=deployment/terraform/single-project destroy -var-file=vars/env.tfvars
```

The salt secret version has `prevent_destroy` set and will block this. That is
intentional — remove it consciously rather than losing it to a teardown you were
running for another reason.
