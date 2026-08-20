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

output "corpus_bucket_uri" {
  description = "Bucket the corpus is staged into. Pass to build_corpus.py --upload."
  value       = "gs://${google_storage_bucket.corpus_bucket.name}"
}

output "corpus_data_store" {
  description = "Data store resource name. Pass to build_corpus.py --ingest."
  value       = local.corpus_data_store
}

output "corpus_serving_config" {
  description = "Serving config the agent queries. Set as CNAV_SEARCH_SERVING_CONFIG in .env for local runs; the deployed service gets it from service.tf."
  value       = local.corpus_serving_config
}
