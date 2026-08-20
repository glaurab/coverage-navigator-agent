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

# Agent Platform Search: the corpus the program researcher cites from.
#
# Three resources, in the order the data moves through them: a bucket that
# scripts/build_corpus.py fills, a data store that indexes it, and a search app
# that serves queries. Nothing here decides what is in the corpus -- that is
# app/data/corpus.py, and the bucket is only ever written by the build script.
#
# The bucket is deliberately *not* wired to a Discovery Engine data connector,
# which is the other way to do this. A connector polls the bucket on a refresh
# interval and re-syncs whatever it finds. That is the right tool for a bucket
# other systems write to, and the wrong one here: this corpus changes when
# somebody edits a Python file and runs a script, so a scheduled poll would
# spend most of the year re-reading fourteen unchanged documents and would still
# leave a window where the index disagreed with app/data/corpus.py. Importing
# explicitly, from the same command that does the upload, keeps the two in step
# and keeps this file declarative -- no null_resource, no local-exec, no
# external data source polling an LRO.

locals {
  corpus_collection = join("/", [
    "projects/${var.project_id}",
    "locations/${var.data_store_region}",
    "collections/default_collection",
  ])

  corpus_data_store = join("/", [
    local.corpus_collection,
    "dataStores/${google_discovery_engine_data_store.corpus.data_store_id}",
  ])

  # What the agent reads as CNAV_SEARCH_SERVING_CONFIG. The engine's serving
  # config, not the data store's: the enterprise-tier features the researcher
  # depends on are configured on the engine.
  corpus_serving_config = join("/", [
    local.corpus_collection,
    "engines/${google_discovery_engine_search_engine.corpus_search.engine_id}",
    "servingConfigs/default_search",
  ])
}

resource "google_storage_bucket" "corpus_bucket" {
  name                        = "${var.project_id}-${var.project_name}-corpus"
  location                    = var.region
  project                     = var.project_id
  uniform_bucket_level_access = true

  # Safe to empty on destroy: every object is reproducible from
  # `uv run --extra corpus python scripts/build_corpus.py`.
  force_destroy = true

  # A published fact sheet is superseded, not edited, and the corpus build is
  # all-or-nothing -- so a bad build is recoverable by looking at yesterday.
  versioning {
    enabled = true
  }

  depends_on = [resource.google_project_service.services]
}

resource "google_discovery_engine_data_store" "corpus" {
  provider = google.billing_override

  project           = var.project_id
  location          = var.data_store_region
  data_store_id     = "${var.project_name}-corpus"
  display_name      = "Coverage Navigator benefit-program corpus"
  industry_vertical = "GENERIC"
  solution_types    = ["SOLUTION_TYPE_SEARCH"]

  # CONTENT_REQUIRED is what makes this an unstructured-file store: the corpus
  # is plain text and PDFs, not JSON documents with a schema.
  content_config = "CONTENT_REQUIRED"

  document_processing_config {
    # Layout parsing, because the CMS assister fact sheets are two-column with
    # callout boxes. The default parser reads those in visual order and
    # interleaves the columns, which turns a table of income limits into a row
    # of unrelated numbers.
    default_parsing_config {
      layout_parsing_config {}
    }

    # Chunk on the layout, so a chunk boundary lands at a heading rather than
    # at a page break, and carry the heading trail into each chunk. The agent
    # searches in CHUNKS mode and quotes what comes back; a chunk that begins
    # "Individuals in this category are eligible" without the heading that says
    # which category is a sentence that means the opposite of the truth for
    # most readers. 500 tokens is roughly one statutory subdivision.
    chunking_config {
      layout_based_chunking_config {
        chunk_size                = 500
        include_ancestor_headings = true
      }
    }
  }

  depends_on = [resource.google_project_service.services]
}

resource "google_discovery_engine_search_engine" "corpus_search" {
  provider = google.billing_override

  project        = var.project_id
  engine_id      = "${var.project_name}-search"
  collection_id  = "default_collection"
  location       = google_discovery_engine_data_store.corpus.location
  display_name   = "Coverage Navigator corpus search"
  data_store_ids = [google_discovery_engine_data_store.corpus.data_store_id]

  search_engine_config {
    # Enterprise tier is what serves extractive segments -- the passage of the
    # document that answers the query, rather than a title and a link. The
    # researcher quotes that passage, so without it there is nothing to cite.
    search_tier = "SEARCH_TIER_ENTERPRISE"
  }
}
