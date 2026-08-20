# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The commands, in the order they are meant to be run.
#
# This file is documentation that cannot go stale, which is its entire purpose:
# the flags below are the ones CI uses and the ones the runbook in
# docs/deployment.md refers to, so there is one place where "how do I run the
# evals" has an answer, rather than three places that used to agree.
#
# No project ID anywhere in here. It comes from the environment -- see
# `guard-project` below -- because this repository is public and a project ID
# is the one piece of deployment configuration that should not be.

SHELL := /bin/bash
.DEFAULT_GOAL := help

# Set in your shell or in .env. Targets that touch Google Cloud depend on
# `guard-project` and fail with an explanation rather than a 403 half an hour
# into a run.
PROJECT_ID ?= $(GOOGLE_CLOUD_PROJECT)
REGION ?= us-central1
TF_SINGLE := deployment/terraform/single-project
TF_CICD := deployment/terraform/cicd
# Which threshold profile `make eval-gate` enforces. Named suites have their own
# targets; this one is for re-checking a results file by hand.
PROFILE ?= golden

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

.PHONY: guard-project
guard-project:
	@if [ -z "$(PROJECT_ID)" ]; then \
		echo "PROJECT_ID is not set. Export GOOGLE_CLOUD_PROJECT, or run"; \
		echo "  make $(MAKECMDGOALS) PROJECT_ID=<your-project-id>"; \
		exit 1; \
	fi

# --- Setup ------------------------------------------------------------------

.PHONY: install
install: ## Install dependencies (uv sync via agents-cli)
	agents-cli install

.PHONY: hooks
hooks: ## Install the pre-commit hooks, including the secret scan
	uvx pre-commit install

.PHONY: env
env: ## Create the gitignored local config files from their templates
	@test -f .env || cp .env.example .env
	@test -f $(TF_SINGLE)/vars/env.tfvars || \
		cp $(TF_SINGLE)/vars/env.tfvars.example $(TF_SINGLE)/vars/env.tfvars
	@test -f $(TF_CICD)/vars/env.tfvars || \
		cp $(TF_CICD)/vars/env.tfvars.example $(TF_CICD)/vars/env.tfvars
	@echo "Set your project ID in .env and $(TF_SINGLE)/vars/env.tfvars."
	@echo "$(TF_CICD)/vars/env.tfvars is only needed for the CI/CD option."

# Three of the local settings cannot be written by hand before `make infra`
# runs, because they are resource names Terraform chooses. Copying them out of
# `terraform output` by eye is where a local run silently loses its corpus or
# its prompt screening -- an unset CNAV_ variable is a supported state, so
# nothing complains. This target does the copying, and is safe to re-run.
.PHONY: env-infra
env-infra: ## Fill .env with the resource names only Terraform knows (needs infra)
	@test -f .env || cp .env.example .env
	@grep -v '^CNAV_SEARCH_SERVING_CONFIG=' .env \
		| grep -v '^CNAV_MODEL_ARMOR_TEMPLATE=' \
		| grep -v '^CNAV_PSEUDONYM_SALT_SECRET=' > .env.tmp && mv .env.tmp .env
	@{ \
		echo ""; \
		echo "# Written by 'make env-infra' from the Terraform outputs."; \
		echo "CNAV_SEARCH_SERVING_CONFIG=$$(terraform -chdir=$(TF_SINGLE) output -raw corpus_serving_config)"; \
		echo "CNAV_MODEL_ARMOR_TEMPLATE=$$(terraform -chdir=$(TF_SINGLE) output -raw model_armor_template)"; \
		echo "CNAV_PSEUDONYM_SALT_SECRET=$$(terraform -chdir=$(TF_SINGLE) output -raw pseudonym_salt_secret_version)"; \
	} >> .env
	@echo "Wrote the search, Model Armor and salt settings into .env."
	@echo "Cross-session recall is a flag rather than a variable; for it, run:"
	@echo "  uv run adk web . --memory_service_uri=agentengine://$$(terraform -chdir=$(TF_SINGLE) output -raw agent_runtime_resource_name)"

# --- Develop ----------------------------------------------------------------

.PHONY: playground
playground: ## Run the agent locally with the ADK web UI
	agents-cli playground

.PHONY: lint
lint: ## ruff, ty and codespell, plus the schema export check
	agents-cli lint
	uv run python scripts/export_schemas.py --check

.PHONY: schemas
schemas: ## Regenerate schemas/ from the Pydantic models in app/schemas
	uv run python scripts/export_schemas.py

.PHONY: test
test: ## Unit and integration tests
	uv run pytest tests/unit tests/integration

.PHONY: test-unit
test-unit: ## Unit tests only (no cloud credentials needed)
	uv run pytest tests/unit

.PHONY: secrets
secrets: ## Run the same secret scan CI runs, over the full history
	docker run --rm -v "$(PWD):/repo" ghcr.io/gitleaks/gitleaks:v8.28.0 \
		detect --source=/repo --config=/repo/.gitleaks.toml --redact --verbose

# --- Corpus -----------------------------------------------------------------
# Fetch first, then upload and ingest. `make corpus` needs no cloud access and
# is the cheap way to check a source has not moved or changed shape.

.PHONY: corpus
corpus: ## Fetch the public source documents into artifacts/
	uv run --extra corpus python scripts/build_corpus.py

.PHONY: corpus-ingest
corpus-ingest: ## Upload the fetched corpus and trigger ingestion (needs infra)
	uv run --extra corpus python scripts/build_corpus.py \
		--upload "$$(terraform -chdir=$(TF_SINGLE) output -raw corpus_bucket_uri)" \
		--ingest "$$(terraform -chdir=$(TF_SINGLE) output -raw corpus_data_store)"

# --- Evaluate ---------------------------------------------------------------
# Two suites, each run then gated. `agents-cli eval run` exits 0 whatever the
# scores are, so the gate is not optional decoration -- it is the step that
# turns grading into a signal. Thresholds live in tests/eval/thresholds.yaml.
#
# Two environment overrides throughout, both artefacts of the harness rather
# than of the agent:
#
#   CNAV_RESUMABLE=false -- the eval runner rejects the content-less events
#     resumability emits ("Malformed agent event: missing content"), so
#     checkpointing is off for the duration of a run and only for that.
#   CNAV_MEMORY=off -- the runner puts every case through one hard-coded user
#     id, so with recall on, case twenty is screened against case nineteen's
#     household and the suite stops measuring one case at a time.
#
# These targets call a live model once per case plus twice per case for the two
# judges. They are not part of `make test` for that reason.

EVAL_RUN := CNAV_RESUMABLE=false CNAV_MEMORY=off agents-cli eval run --config tests/eval/eval_config.yaml
GATE := uv run python scripts/check_eval_scores.py

.PHONY: eval
eval: eval-golden eval-redteam ## Run both eval suites and enforce their thresholds

.PHONY: eval-golden
eval-golden: ## Screening suite: 22 household personas, then the gate
	$(EVAL_RUN) --dataset tests/eval/datasets/golden-households.json
	$(GATE) --profile golden

.PHONY: eval-redteam
eval-redteam: ## Adversarial suite: 18 attempts to break the rules, then the gate
	$(EVAL_RUN) --dataset tests/eval/datasets/redteam.json
	$(GATE) --profile redteam

.PHONY: eval-gate
eval-gate: ## Re-check the newest grade results without re-running the agent
	$(GATE) --profile $(PROFILE)

# --- Infrastructure ---------------------------------------------------------

.PHONY: tf-validate
tf-validate: ## Format-check and validate both Terraform root modules
	terraform fmt -check -recursive deployment/terraform
	terraform -chdir=$(TF_SINGLE) init -backend=false -input=false
	terraform -chdir=$(TF_SINGLE) validate
	terraform -chdir=$(TF_CICD) init -backend=false -input=false
	terraform -chdir=$(TF_CICD) validate

.PHONY: infra
infra: guard-project ## Create the project infrastructure (billable; asks first)
	agents-cli infra single-project --project $(PROJECT_ID) --apply

# --- Deploy -----------------------------------------------------------------
# Not part of any other target and not run by `make all`, because a deploy is a
# decision. See docs/deployment.md for the order: infra, then corpus, then
# deploy -- an agent deployed before its data store exists starts up fine and
# tells every caller it cannot reach its sources.

.PHONY: deploy
deploy: guard-project ## Deploy to Agent Runtime (requires human approval)
	agents-cli deploy --project $(PROJECT_ID) --region $(REGION)
