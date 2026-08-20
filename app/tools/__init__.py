"""The agent's tool surface, grouped the way the agents that own them are.

Grouping matters: an agent handed every tool has to reason about which of them
is irrelevant on every turn, and a submission tool in reach of an intake agent
is a submission tool that can fire early. Each specialist gets exactly its
group.
"""

from __future__ import annotations

from app.tools.application import (
    build_required_document_checklist,
    draft_application_form_fields,
    evaluate_application_draft_completeness,
)
from app.tools.eligibility import (
    calculate_federal_poverty_level_percentage,
    screen_aca_premium_subsidy_eligibility,
    screen_hospital_charity_care_eligibility,
    screen_medicaid_eligibility_for_household,
)
from app.tools.intake import record_household_profile, record_income_details
from app.tools.research import search_benefit_program_corpus
from app.tools.submission import (
    escalate_to_human_navigator,
    submit_benefit_application_package,
)

INTAKE_TOOLS = (
    record_household_profile,
    record_income_details,
)

SCREENING_TOOLS = (
    calculate_federal_poverty_level_percentage,
    screen_medicaid_eligibility_for_household,
    screen_aca_premium_subsidy_eligibility,
    screen_hospital_charity_care_eligibility,
)

RESEARCH_TOOLS = (search_benefit_program_corpus,)

CHECKLIST_TOOLS = (build_required_document_checklist,)

DRAFTING_TOOLS = (draft_application_form_fields,)

REVIEW_TOOLS = (evaluate_application_draft_completeness,)

SUBMISSION_TOOLS = (submit_benefit_application_package,)

HANDOFF_TOOLS = (escalate_to_human_navigator,)

ALL_TOOLS = (
    *INTAKE_TOOLS,
    *SCREENING_TOOLS,
    *RESEARCH_TOOLS,
    *CHECKLIST_TOOLS,
    *DRAFTING_TOOLS,
    *REVIEW_TOOLS,
    *SUBMISSION_TOOLS,
    *HANDOFF_TOOLS,
)

__all__ = [
    "ALL_TOOLS",
    "CHECKLIST_TOOLS",
    "DRAFTING_TOOLS",
    "HANDOFF_TOOLS",
    "INTAKE_TOOLS",
    "RESEARCH_TOOLS",
    "REVIEW_TOOLS",
    "SCREENING_TOOLS",
    "SUBMISSION_TOOLS",
    "build_required_document_checklist",
    "calculate_federal_poverty_level_percentage",
    "draft_application_form_fields",
    "escalate_to_human_navigator",
    "evaluate_application_draft_completeness",
    "record_household_profile",
    "record_income_details",
    "screen_aca_premium_subsidy_eligibility",
    "screen_hospital_charity_care_eligibility",
    "screen_medicaid_eligibility_for_household",
    "search_benefit_program_corpus",
    "submit_benefit_application_package",
]
