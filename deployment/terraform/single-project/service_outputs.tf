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

output "agent_runtime_resource_name" {
  description = "Agent Runtime resource name"
  # .id, not .name: the provider's `name` is the bare numeric engine id, and
  # this output is read by a human following .env.example to build an
  # `agentengine://` memory service URI. A bare id resolves against
  # GOOGLE_CLOUD_LOCATION, which this agent pins to `global` for model calls,
  # so the URI would point at a region the Memory Bank does not live in. The
  # fully qualified name carries its own location and cannot be misread.
  value = google_vertex_ai_reasoning_engine.app.id
}
