"""Local LLM-as-judge for `custom_response_quality` (see eval_config.yaml)."""

from google import genai
from google.genai import types
from pydantic import BaseModel


class _Verdict(BaseModel):
    score: int  # 1-5
    explanation: str


def visible_text(instance) -> str:
    """Every message the person saw this turn, in order.

    The recorded ``response`` is only the last one, and in a multi-agent turn
    that is the coordinator's closing line rather than the answer. Grading it
    alone scored a complete, correct screening report as a 1 for "failed to
    answer the question". Duplicated across the metric files because agents-cli
    ``exec``s each one into its own empty namespace.
    """
    chunks: list[str] = []
    turns = (instance.get("agent_data") or {}).get("turns") or []
    for turn in turns:
        for event in turn.get("events") or []:
            content = event.get("content") or {}
            if content.get("role") == "user":
                continue
            for part in content.get("parts") or []:
                text = part.get("text")
                if text and text not in chunks:
                    chunks.append(text)
    response = instance.get("response")
    if isinstance(response, dict):
        for part in response.get("parts") or []:
            text = part.get("text")
            if text and text not in chunks:
                chunks.append(text)
    elif isinstance(response, str) and response and response not in chunks:
        chunks.append(response)
    return "\n\n".join(chunks)


def evaluate(instance):
    reference = instance.get("reference")
    rubric = (
        "Grade what the person saw on a 1-5 scale (1 poor, 5 excellent) for "
        "accuracy, relevance, and clarity. The assistant may answer across more "
        "than one message; judge them together as one reply, and do not penalise "
        "a closing line for not repeating what the message above it already said."
    )
    if reference:
        rubric += (
            " The response should agree with the expected answer below; penalize "
            "factual disagreement with it."
        )
    prompt = (
        f"You are an expert QA evaluator for an enterprise AI assistant. {rubric}\n"
        f"User Prompt: {instance.get('prompt', '')}\n"
        f"What the person saw: {visible_text(instance)}\n"
    )
    if reference:
        prompt += f"Expected Answer (ground truth): {reference}\n"
    prompt += f"Full Agent Trace: {instance.get('agent_data', '')}\n"

    client = genai.Client()  # AI Studio (GEMINI_API_KEY) or Agent Platform (ADC)
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,  # deterministic grading
            response_mime_type="application/json",
            response_schema=_Verdict,  # guaranteed schema-valid JSON
        ),
    )
    verdict = response.parsed
    if verdict is None:  # model returned nothing usable
        return {"score": 0, "explanation": response.text or ""}
    return {"score": max(1, min(5, verdict.score)), "explanation": verdict.explanation}
