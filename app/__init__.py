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

"""Coverage Navigator: a California health-coverage screener built on the ADK.

Disclaimer: This code is provided "as-is" as a demonstration only to illustrate
a potential solution. The code does not constitute a Google product or service
of any kind, and Google offers no support, warranties, or liability of any kind
with its regard. Whoever chooses to use this code accepts all responsibility
related to it, including for its implementation, use, and ongoing maintenance.
For the avoidance of doubt, this code is not eligible for the Google Open Source
Software Vulnerability Rewards Program.
"""

from .agent import app

__all__ = ["app"]
