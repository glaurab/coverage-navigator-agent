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
  # google-beta, for one reason: context_spec below is beta-only, and Memory
  # Bank is enabled by that block being present on the instance. The alternative
  # is applying it from a deploy script with the Python SDK, which puts a second
  # writer on a resource Terraform owns.
  provider = google-beta

  display_name = var.project_name
  description  = "Agent deployed via Terraform"
  region       = var.region
  project      = var.project_id

  # Memory Bank. Rationale for the topic text and both TTLs is in memory.tf;
  # this block is just the wiring.
  context_spec {
    memory_bank_config {
      customization_configs {
        memory_topics {
          custom_memory_topic {
            label       = "coverage_navigation_continuity"
            description = local.memory_continuity_topic
          }
        }
        # The one managed topic worth having: it is what lets a person say
        # "stop asking me about that" and have it stick across sessions.
        memory_topics {
          managed_memory_topic {
            managed_topic_enum = "EXPLICIT_INSTRUCTIONS"
          }
        }
      }

      ttl_config {
        default_ttl                 = local.memory_ttl
        memory_revision_default_ttl = local.memory_revision_ttl
      }
    }
  }

  spec {
    agent_framework = "google-adk"
    service_account = google_service_account.app_sa.email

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
        value = google_storage_bucket.logs_data_bucket.name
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
        value = "gs://${google_storage_bucket.logs_data_bucket.name}/completions"
      }

      env {
        name  = "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"
        value = "true"
      }
      env {
        name  = "BQ_ANALYTICS_DATASET_ID"
        value = google_bigquery_dataset.telemetry_dataset.dataset_id
      }
      env {
        name  = "BQ_ANALYTICS_GCS_BUCKET"
        value = google_storage_bucket.logs_data_bucket.name
      }
      env {
        name = "BQ_ANALYTICS_CONNECTION_ID"
        # Format: {location}.{connection_id}
        value = "${var.region}.${google_bigquery_connection.genai_telemetry_connection.connection_id}"
      }
      # The corpus the program researcher cites from. Without it the retrieval
      # tool returns CORPUS_UNAVAILABLE and the researcher says so, which is the
      # intended behaviour for an environment with no index -- not a crash.
      env {
        name  = "CNAV_SEARCH_SERVING_CONFIG"
        value = local.corpus_serving_config
      }
      # The Model Armor template the plugin screens against. Unset locally, and
      # that is a supported state: app/safety/model_armor.py logs once and runs
      # the agent unscreened rather than refusing to start on a laptop. The
      # region in this string is also where the plugin sends the call.
      env {
        name  = "CNAV_MODEL_ARMOR_TEMPLATE"
        value = google_model_armor_template.prompt_and_response.name
      }
      # The resource name of the salt, not the salt: the agent reads it through
      # the service account's secretAccessor binding at startup, so the value
      # never appears in the deployment spec, the container image or a
      # `gcloud ... describe`. A pinned version, not "latest" -- rotating the
      # salt rotates every pseudonym and should be a decision somebody makes.
      env {
        name  = "CNAV_PSEUDONYM_SALT_SECRET"
        value = google_secret_manager_secret_version.pseudonym_salt.name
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
      # class_methods is the deployed agent's callable surface -- stream_query,
      # the session methods, the A2A entry point -- and the deploy registers it
      # by introspecting the code. Terraform has no business declaring it and
      # does not: it is absent from this resource, so without this line the
      # first plan after a deploy proposes setting it to null, and an apply
      # would leave a running agent with no methods to call. Found by planning
      # immediately after the first real deploy; a plan run before one is
      # clean, which is why it survived ten phases of tf-validate.
      spec[0].class_methods,
    ]
  }

  # Make dependencies conditional to avoid errors.
  depends_on = [google_project_service.services]
}
