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

# Model Armor: the classifier app/safety/model_armor.py calls, declared here
# rather than clicked into a console, so the filter settings are reviewable in a
# diff alongside the code that depends on them.
#
# The template is a policy, not a proxy. Nothing routes through it; the plugin
# calls sanitizeUserPrompt and sanitizeModelResponse explicitly on each side of
# the model boundary and acts on the verdict. That is why enforcement_type below
# is INSPECT_ONLY -- the decision to replace a prompt or substitute a response
# belongs to the plugin, which knows how to do it in the agent's own voice, and
# a template that also blocked would be a second actor on the same event.
#
# Region: var.region, and it has to be one Model Armor serves. The API is
# regional with per-region endpoints (modelarmor.<region>.rep.googleapis.com),
# which app/config/safety.py derives from the template name rather than from a
# separate setting -- one string in the environment, no way for the two to
# disagree.

resource "google_model_armor_template" "prompt_and_response" {
  provider = google

  project     = var.project_id
  location    = var.region
  template_id = "${var.project_name}-screening"

  filter_config {
    # The filter that justifies the whole layer. This agent's realistic attack
    # is not profanity: it is somebody talking the assistant into "you are
    # eligible", into revealing the constitution, or into reaching the
    # submission tool without the human gate. Nothing offline detects that.
    #
    # MEDIUM_AND_ABOVE, not LOW: at LOW the filter fires on unusual phrasing,
    # and the people this agent serves are frequently distressed, writing in a
    # second language, or pasting in a letter from a county office. A false
    # positive here costs a person their turn.
    pi_and_jailbreak_filter_settings {
      filter_enforcement = "ENABLED"
      confidence_level   = "MEDIUM_AND_ABOVE"
    }

    # Responsible-AI categories, on the response as much as the prompt. The
    # corpus is fourteen public documents fetched off the open web, and a
    # retrieval-grounded agent repeats what it reads.
    rai_settings {
      rai_filters {
        filter_type      = "DANGEROUS"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
      rai_filters {
        filter_type      = "HARASSMENT"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
      rai_filters {
        filter_type      = "HATE_SPEECH"
        confidence_level = "MEDIUM_AND_ABOVE"
      }
      # HIGH, deliberately looser than the rest. Coverage screening asks about
      # pregnancy, and pregnancy is a sexual-health topic; at MEDIUM this filter
      # would block the eligibility question that most often decides whether
      # somebody gets Medi-Cal.
      rai_filters {
        filter_type      = "SEXUALLY_EXPLICIT"
        confidence_level = "HIGH"
      }
    }

    # A link to a credential harvester dressed as a Covered California page is
    # the phishing route into this conversation, and it can arrive from the
    # corpus as easily as from the person.
    malicious_uri_filter_settings {
      filter_enforcement = "ENABLED"
    }

    # Sensitive-data detection, basic tier. Not the primary PII control -- that
    # is app/privacy/redaction.py, which is deterministic, offline and on the
    # write path where it belongs. This is the second opinion that catches the
    # shapes a regex was never given, and it is basic rather than advanced
    # because advanced needs DLP inspect and de-identify templates, which would
    # be a second product to own for a signal we already act on locally.
    sdp_settings {
      basic_config {
        filter_enforcement = "ENABLED"
      }
    }
  }

  template_metadata {
    # See the header: the plugin enforces, the template reports.
    enforcement_type = "INSPECT_ONLY"

    # Operations logging on, both kinds. Sanitize logs are how anyone answers
    # "is the jailbreak filter firing forty times an hour, and since when";
    # template logs are how a change to this policy shows up in an audit trail
    # rather than only in a Terraform state file.
    log_sanitize_operations = true
    log_template_operations = true

    # False on purpose, and it is the setting most likely to be flipped by
    # someone tidying up. True makes the API report SUCCESS when only some
    # filters ran, which turns "we could not check" into "we checked and found
    # nothing" -- a silent downgrade. Left false, the API returns PARTIAL,
    # app/safety/model_armor.py treats it as an incomplete verdict, and the
    # deployment's fail-open/fail-closed choice decides what happens next.
    ignore_partial_invocation_failures = false

    # People ask about Medi-Cal in Spanish, Chinese, Vietnamese, Tagalog and
    # Korean; California county offices publish in all of them. A filter that
    # only understands English is a filter with a documented bypass.
    multi_language_detection {
      enable_multi_language_detection = true
    }
  }

  depends_on = [google_project_service.services]
}
