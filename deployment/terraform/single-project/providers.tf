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

terraform {
  required_version = ">= 1.0.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.28.0"
    }
    # Only google_vertex_ai_reasoning_engine uses this, and only for
    # context_spec (Memory Bank), which the GA provider does not expose.
    #
    # The floor is higher than the GA pin above and that is not an oversight.
    # 7.28 has context_spec, but its memory_bank_config accepts only ttl_config
    # and the two model settings -- the customization_configs block that
    # declares our memory topics fails to plan with "Blocks of type
    # customization_configs are not expected here", which is what a provider
    # says when a field is too new rather than wrong. Bisected against the
    # registry: absent through 7.39, present from 7.40.
    google-beta = {
      source  = "hashicorp/google-beta"
      version = ">= 7.40.0, < 8.0.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.7.0"
    }
  }
}

provider "google" {
  alias                 = "billing_override"
  billing_project       = var.project_id
  region                = var.region
  user_project_override = true
}
