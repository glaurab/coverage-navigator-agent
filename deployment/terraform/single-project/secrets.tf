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

# The one genuine secret this agent has.
#
# Everything else it needs is an identity, not a credential: the service account
# authenticates to Vertex, Search, Model Armor and BigQuery through ADC, and
# there is no third-party API key because the submission tool deliberately does
# not file anything -- it queues a package for a human navigator. A repository
# with one secret in it is a repository where that secret gets the attention it
# deserves.
#
# What it protects: app/privacy/pseudonym.py hashes the caller-supplied user id
# into the analytics records so BigQuery has a grouping key that is not a case
# number. The input space is enumerable -- county case numbers, member ids,
# email addresses -- so an unkeyed digest would be a dictionary attack rather
# than a one-way function. The salt is what makes it a keyed HMAC, and it is
# useful only for as long as it is not in the log export, the container image or
# this repository.

resource "random_password" "pseudonym_salt" {
  length  = 64
  special = false
}

resource "google_secret_manager_secret" "pseudonym_salt" {
  project   = var.project_id
  secret_id = "${var.project_name}-pseudonym-salt"

  replication {
    auto {}
  }

  labels = {
    managed-by = "terraform"
  }

  depends_on = [resource.google_project_service.services]
}

resource "google_secret_manager_secret_version" "pseudonym_salt" {
  secret      = google_secret_manager_secret.pseudonym_salt.id
  secret_data = random_password.pseudonym_salt.result

  lifecycle {
    # Rotating the salt rotates every pseudonym, so analytics before the
    # rotation stop joining to analytics after it. That is what a rotation
    # means here and it is fine -- but it should be a decision somebody makes,
    # not something a `terraform apply` does because the random provider was
    # re-seeded. Rotate by tainting this resource on purpose.
    prevent_destroy = true
  }
}

# Read, and only read, and only this secret. Not roles/secretmanager.admin and
# not project-wide: the running agent needs one value and must not be able to
# add a version, list the project's other secrets, or read a secret somebody
# adds next year.
resource "google_secret_manager_secret_iam_member" "app_sa_reads_pseudonym_salt" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.pseudonym_salt.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.app_sa.email}"
}

# Agent Runtime runs the agent as the Vertex AI service agent in some
# configurations, so it needs the same read.
resource "google_secret_manager_secret_iam_member" "vertex_sa_reads_pseudonym_salt" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.pseudonym_salt.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_project_service_identity.vertex_sa.member
}
