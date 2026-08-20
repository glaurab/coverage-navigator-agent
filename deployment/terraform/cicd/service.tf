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

locals {
  dummy_source_b64 = trimspace(file("${path.module}/../shared/dummy_source.b64"))
}

resource "google_vertex_ai_reasoning_engine" "app" {
  for_each = local.deploy_project_ids

  display_name = var.project_name
  description  = "Agent deployed via Terraform"
  region       = var.region
  project      = each.value

  spec {
    agent_framework = "google-adk"
    service_account = google_service_account.app_sa[each.key].email

    deployment_spec {
      min_instances         = 1
      max_instances         = 10
      container_concurrency = 9

      resource_limits = {
        cpu    = "4"
        memory = "8Gi"
      }

      env {
        name  = "LOGS_BUCKET_NAME"
        value = google_storage_bucket.logs_data_bucket[each.value].name
      }

      # GOOGLE_CLOUD_PROJECT is reserved by Agent Runtime (the platform injects
      # it) and rejected in deployment_spec.env; GOOGLE_CLOUD_LOCATION is allowed.
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = "global"
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "True"
      }

      env {
        name  = "OTEL_SERVICE_NAME"
        value = "coverage-navigator-agent"
      }

      env {
        name  = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
        value = "NO_CONTENT"
      }

      env {
        name  = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"
        value = "false"
      }

      env {
        name  = "OTEL_SEMCONV_STABILITY_OPT_IN"
        value = "gen_ai_latest_experimental"
      }

      env {
        name  = "OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT"
        value = "jsonl"
      }

      env {
        # Not "upload", which is the stock hook. That one writes whole
        # prompts and whole responses to the bucket verbatim, and it ignores
        # OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT above -- that
        # setting governs spans and events only. For an agent holding income,
        # immigration status and health conditions, the stock hook is a data
        # incident with a dashboard on top. This one redacts first and then
        # delegates to it; see app/observability/completion_hook.py. The name
        # resolves through the entry point declared in pyproject.toml.
        name  = "OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK"
        value = "redacting-upload"
      }

      env {
        name  = "OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH"
        value = "gs://${google_storage_bucket.logs_data_bucket[each.value].name}/completions"
      }

      env {
        name  = "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"
        value = "true"
      }
      env {
        name  = "BQ_ANALYTICS_DATASET_ID"
        value = google_bigquery_dataset.telemetry_dataset[each.key].dataset_id
      }
      env {
        name  = "BQ_ANALYTICS_GCS_BUCKET"
        value = google_storage_bucket.logs_data_bucket[each.value].name
      }
      env {
        name = "BQ_ANALYTICS_CONNECTION_ID"
        # Format: {location}.{connection_id}
        value = "${var.region}.${google_bigquery_connection.genai_telemetry_connection[each.key].connection_id}"
      }

      # The three settings that come from the other root module. Omitted rather
      # than blanked when unset -- see the block comment in variables.tf for
      # what each absence costs.
      dynamic "env" {
        for_each = lookup(var.search_serving_config, each.key, "") == "" ? [] : [1]
        content {
          name  = "CNAV_SEARCH_SERVING_CONFIG"
          value = var.search_serving_config[each.key]
        }
      }

      dynamic "env" {
        for_each = lookup(var.model_armor_template, each.key, "") == "" ? [] : [1]
        content {
          name  = "CNAV_MODEL_ARMOR_TEMPLATE"
          value = var.model_armor_template[each.key]
        }
      }

      dynamic "env" {
        for_each = lookup(var.pseudonym_salt_secret, each.key, "") == "" ? [] : [1]
        content {
          name  = "CNAV_PSEUDONYM_SALT_SECRET"
          value = var.pseudonym_salt_secret[each.key]
        }
      }
    }

    source_code_spec {
      inline_source {
        source_archive = local.dummy_source_b64
      }
      image_spec {}
    }
  }

  # Terraform creates the resource with a placeholder source build; CI/CD
  # overwrites the same source_code_spec with the real code. The deploy writes
  # source_code_spec, so the placeholder must use it too — a container_spec
  # placeholder would be left alongside it and Agent Engine rejects the update.
  # Ignore the spec and deployment_spec so Terraform never reverts the deployed agent.
  lifecycle {
    ignore_changes = [
      spec[0].container_spec,
      spec[0].source_code_spec,
      spec[0].deployment_spec,
      # See the same line in ../single-project/service.tf: the deploy registers
      # the agent's callable surface here, Terraform never declares it, and
      # without this an apply after a deploy strips every method off a running
      # agent. It matters more in this module than in that one, because here
      # the applies are a pipeline rather than a person.
      spec[0].class_methods,
    ]
  }

  # Make dependencies conditional to avoid errors.
  depends_on = [google_project_service.deploy_project_services]
}
