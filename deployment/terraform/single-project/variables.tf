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

variable "project_id" {
  type        = string
  description = "Google Cloud Project ID for resource deployment."
}

variable "region" {
  type        = string
  description = "Google Cloud region for resource deployment."
  default     = "us-central1"
}

# 'us' rather than the 'global' default: the corpus is public documents, but a
# query carries whatever the person typed, and this agent's users type about
# their income, their pregnancy and their immigration status. Pinning the data
# store to the US keeps that text in one jurisdiction for no extra cost.
variable "data_store_region" {
  type        = string
  description = "Location for the Agent Platform Search data store. Only 'global', 'us' and 'eu' are valid; this is a separate axis from var.region and the two do not have to match."
  default     = "us"

  validation {
    condition     = contains(["global", "us", "eu"], var.data_store_region)
    error_message = "Agent Platform Search data stores exist only in 'global', 'us' or 'eu'."
  }
}

variable "telemetry_logs_filter" {
  type        = string
  description = "Log Sink filter for capturing telemetry data. Captures logs with the `traceloop.association.properties.log_type` attribute set to `tracing`."
  default     = "labels.service_name=\"coverage-navigator-agent\" labels.type=\"agent_telemetry\""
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
    # Query the corpus. Viewer, not editor: the running agent searches the
    # index and must not be able to change what is in it -- ingestion is a
    # deliberate act performed by scripts/build_corpus.py, not by the agent.
    "roles/discoveryengine.viewer",
    # Call sanitizeUserPrompt and sanitizeModelResponse against the template in
    # safety.tf. User, not admin: the running agent must be able to be screened
    # by the policy and unable to relax it, or a prompt injection that reached a
    # tool could turn the filter off and then ask again.
    "roles/modelarmor.user",
  ]
}
