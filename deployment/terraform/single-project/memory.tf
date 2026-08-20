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

# Memory Bank policy: what may be remembered about a person, and for how long.
#
# This is the only declaration of it. The recipe this pattern comes from keeps
# the same object in Python and applies it from a deploy script, which works
# when the deploy script owns the Agent Engine instance -- here Terraform owns
# it, so a Python copy would be a second source of truth that nothing reconciles.
# The agent's own code holds no memory policy at all; app/memory/writer.py
# decides what is *sent*, and the block below decides what is *kept*.
#
# The split those two enforce together, which is the actual design:
#
#   case data      -> session state, Agent Platform Sessions, never extracted
#   continuity     -> Memory Bank, scrubbed, topic-gated, expiring
#
# The household profile, income figures, FPL assessment and eligibility findings
# stay in the session. What crosses into memory is the thin layer that makes a
# second conversation cheaper than the first.

locals {
  # Why not the managed topics: USER_PERSONAL_INFO is documented as extracting
  # names, relationships and important dates. For a weather assistant that is a
  # nice touch; for an agent that hears about somebody's pregnancy, immigration
  # status and income it is a standing instruction to persist exactly the wrong
  # things. So the allow-list is written out, and the deny-list with it --
  # topics gate persistence, and a topic that only says what to keep leaves the
  # extractor to guess about everything else.
  memory_continuity_topic = join(" ", [
    "How to pick up where this person left off in a health-coverage screening.",
    "Remember only: the language and reading level they prefer; which programs",
    "they have already been screened for and whether each came back likely,",
    "unlikely or unclear; how far they got -- profile recorded, screening done,",
    "checklist built, application drafted, package submitted, referred to a",
    "human navigator; the county they are applying in; and any question they",
    "have already answered so they are not asked it twice.",
    "Do NOT remember: names, dates of birth, addresses, phone numbers, email",
    "addresses, Social Security or ITIN numbers, medical record or case numbers,",
    "income amounts, immigration status, pregnancy, disability, or any medical",
    "condition or diagnosis. If a fact would identify the person or describe",
    "their health or immigration situation, it belongs in the session record,",
    "not here.",
  ])

  # 400 days. Not a round number picked for feel: HHS republishes the poverty
  # guidelines every January and every threshold this agent screens against
  # moves with them, so a memory recording "screened as likely eligible" that
  # outlives its guideline year describes a result the current numbers may not
  # reproduce. One annual enrolment cycle plus a month of slack is long enough
  # to recognise someone who comes back next open enrolment, and short enough
  # that nothing here quietly becomes a permanent record of who asked for help.
  memory_ttl = "34560000s"

  # 90 days for superseded revisions. They exist so a bad consolidation can be
  # traced and rolled back, which is an operational need measured in days --
  # and each one is another copy of the same personal data.
  memory_revision_ttl = "7776000s"
}
