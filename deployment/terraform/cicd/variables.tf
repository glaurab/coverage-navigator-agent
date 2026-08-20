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

variable "project_name" {
  type        = string
  description = "Project name used as a base for resource naming"
  default     = "coverage-navigator-agent"
}

variable "prod_project_id" {
  type        = string
  description = "**Production** Google Cloud Project ID for resource deployment."
}

variable "staging_project_id" {
  type        = string
  description = "**Staging** Google Cloud Project ID for resource deployment."
}

variable "cicd_runner_project_id" {
  type        = string
  description = "Google Cloud Project ID where CI/CD pipelines will execute."
}

variable "region" {
  type        = string
  description = "Google Cloud region for resource deployment."
  default     = "us-central1"
}

variable "host_connection_name" {
  description = "Name of the host connection to create in Cloud Build"
  type        = string
  default     = "coverage-navigator-agent-github-connection"
}

variable "repository_name" {
  description = "Name of the repository you'd like to connect to Cloud Build"
  type        = string
}

variable "app_sa_roles" {
  description = "List of roles to assign to the application service account"
  type        = list(string)
  default = [

    "roles/aiplatform.user",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
    "roles/storage.admin",
    "roles/serviceusage.serviceUsageConsumer",
    "roles/bigquery.dataOwner",
    "roles/bigquery.jobUser",
  ]
}

variable "cicd_roles" {
  description = "List of roles to assign to the CICD runner service account in the CICD project"
  type        = list(string)
  default = [
    "roles/storage.admin",
    "roles/aiplatform.user",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
    "roles/artifactregistry.writer",
    "roles/cloudbuild.builds.builder"
  ]
}

variable "cicd_sa_deployment_required_roles" {
  description = "List of roles to assign to the CICD runner service account for the Staging and Prod projects."
  type        = list(string)
  default = [
    "roles/iam.serviceAccountUser",
    "roles/aiplatform.user",
    "roles/storage.admin"
  ]
}

variable "repository_owner" {
  description = "Owner of the Git repository - username or organization"
  type        = string
}




variable "create_repository" {
  description = "Flag indicating whether to create a new Git repository"
  type        = bool
  default     = false
}

# ---------------------------------------------------------------------------
# Application settings the single-project module creates as resources.
#
# This module cannot reference them: the corpus, the Model Armor template and
# the pseudonymisation salt live in another root module with its own state, and
# a data source would make every plan here depend on that apply having run.
# They arrive as values instead, keyed by environment so staging and prod get
# their own -- one shared salt would join two environments' analytics into one
# population, and one shared corpus would have staging traffic reading prod's
# index.
#
# All three default to empty, and empty means the env var is omitted rather than
# set blank. Each absence is a documented degradation, not a failure: no corpus
# and the researcher reports CORPUS_UNAVAILABLE, no template and the agent runs
# unscreened after one warning, no salt and pseudonyms stop being stable across
# restarts after one ERROR. A CI/CD deploy to a real environment should set all
# three; a first bring-up can set none and still get a running agent.
# ---------------------------------------------------------------------------

variable "search_serving_config" {
  description = "Per-environment Agent Platform Search serving config, keyed by \"staging\"/\"prod\". Read the single-project module's corpus_serving_config output."
  type        = map(string)
  default     = {}
}

variable "model_armor_template" {
  description = "Per-environment Model Armor template resource name, keyed by \"staging\"/\"prod\". Read the single-project module's model_armor_template output."
  type        = map(string)
  default     = {}
}

# The secret is owned by the module that created it, and so is the IAM on it.
# Whoever sets this must also grant roles/secretmanager.secretAccessor on that
# specific version to google_service_account.app_sa[<env>] here -- the binding
# in single-project/secrets.tf covers that module's own service account only.
variable "pseudonym_salt_secret" {
  description = "Per-environment Secret Manager version holding the pseudonymisation salt, keyed by \"staging\"/\"prod\". Pin a version, not \"latest\": rotating the salt rotates every pseudonym, so it should be a decision rather than a side effect of a deploy."
  type        = map(string)
  default     = {}
}
