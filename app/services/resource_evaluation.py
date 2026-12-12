import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.prompts.resource_evaluation import RESOURCE_EVALUATION_SYSTEM_PROMPT
from app.schemas.resources import (
    Difficulty,
    EvaluationStatus,
    ResourceEvaluation,
    ResourceEvaluationResponse,
    ResourceType,
)
from app.services.llm import get_gemini_chat_model_candidates

logger = logging.getLogger("uvicorn.error")
MAX_EVALUATION_TEXT_CHARS = 12_000


class ResourceEvaluationError(Exception):
    pass


def _topic_coverage(values: list[str], valid_terms: list[str]) -> list[str]:
    lookup = {term.casefold().strip(): term for term in valid_terms}
    return list(
        dict.fromkeys(
            lookup[value.casefold().strip()]
            for value in values
            if value.casefold().strip() in lookup
        )
    )


def parse_resource_evaluation(
    result: Any,
    allowed_topic_terms: list[str],
) -> ResourceEvaluation:
    try:
        if isinstance(result, ResourceEvaluation):
            raw = result.model_dump()
        elif isinstance(result, BaseModel):
            raw = result.model_dump()
        elif isinstance(result, dict):
            raw = dict(result)
        elif isinstance(result, str):
            raw = ResourceEvaluationResponse.model_validate_json(result).model_dump()
        else:
            raise ValueError("Expected a resource evaluation.")

        raw["topic_coverage"] = _topic_coverage(
            raw.get("topic_coverage", []),
            allowed_topic_terms,
        )
        return ResourceEvaluation.model_validate(raw)
    except (ValidationError, ValueError, TypeError, AttributeError) as error:
        raise ResourceEvaluationError(
            "Gemini returned an invalid resource evaluation."
        ) from error


def evaluate_resource_content(
    topic_title: str,
    subtopics: list[str],
    page_text: str,
) -> ResourceEvaluation:
    if not page_text.strip():
        raise ResourceEvaluationError("No readable page content is available to evaluate.")

    try:
        candidates = get_gemini_chat_model_candidates()
    except RuntimeError as error:
        raise ResourceEvaluationError(
            "GEMINI_API_KEY is required to evaluate learning resources."
        ) from error

    messages = [
        SystemMessage(content=RESOURCE_EVALUATION_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Curriculum topic: {topic_title}\n"
                f"Subtopics: {subtopics!r}\n"
                "The following text was extracted from the accessible page. "
                "It may be incomplete; do not infer missing content.\n\n"
                f"PAGE TEXT:\n{page_text[:MAX_EVALUATION_TEXT_CHARS]}"
            )
        ),
    ]
    response = None
    for index, (model_name, candidate) in enumerate(candidates):
        model = candidate.with_structured_output(ResourceEvaluationResponse)
        try:
            response = model.invoke(messages)
            break
        except Exception as error:
            description = f"{type(error).__name__} {error}".upper()
            status_code = getattr(error, "status_code", None)
            if callable(status_code):
                status_code = status_code()
            if status_code is None:
                status_code = getattr(error, "code", None)
                if callable(status_code):
                    status_code = status_code()
            if status_code == 429 or any(
                marker in description
                for marker in ("RESOURCE_EXHAUSTED", "RATE LIMIT", "TOO MANY REQUESTS")
            ):
                message = "Gemini's request limit was reached; this page was not evaluated."
            elif status_code in (401, 403):
                message = "Gemini rejected the API key or account permissions."
            elif (
                status_code in (502, 503, 504)
                or "UNAVAILABLE" in description
                or "MODELNOTFOUND" in description
            ) and index + 1 < len(candidates):
                logger.warning(
                    "Gemini evaluation model %s unavailable; trying fallback %s.",
                    model_name,
                    candidates[index + 1][0],
                )
                continue
            elif status_code in (502, 503, 504) or "UNAVAILABLE" in description:
                message = "Gemini is temporarily unavailable; this page was not evaluated."
            elif status_code == 400 or "INVALID_ARGUMENT" in description:
                message = "Gemini rejected the evaluation request; this page was not evaluated."
            else:
                message = "Gemini could not evaluate this page's content."
            logger.warning(
                "Gemini resource evaluation failed for %s (%s, status %s).",
                model_name,
                type(error).__name__,
                status_code,
            )
            raise ResourceEvaluationError(message) from error

    if response is None:
        raise ResourceEvaluationError("Gemini could not evaluate this page's content.")

    return parse_resource_evaluation(
        response,
        [topic_title, *subtopics],
    )
