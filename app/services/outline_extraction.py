import base64
import logging
from collections.abc import Mapping
from numbers import Integral
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.prompts.outline_extraction import OUTLINE_EXTRACTION_SYSTEM_PROMPT
from app.schemas.outline import ChapterOutline
from app.services.image_processing import PreparedImage
from app.services.llm import get_gemini_chat_model

logger = logging.getLogger(__name__)


class OutlineExtractionError(Exception):
    status_code = 502


class MissingGeminiKeyError(OutlineExtractionError):
    status_code = 503


class GeminiRateLimitError(OutlineExtractionError):
    status_code = 429


class GeminiUnavailableError(OutlineExtractionError):
    status_code = 503


class InvalidExtractionOutputError(OutlineExtractionError):
    status_code = 502


class NoReadableTopicsError(OutlineExtractionError):
    status_code = 422


def parse_outline_output(output: Any) -> ChapterOutline:
    try:
        if isinstance(output, ChapterOutline):
            outline = output
        elif isinstance(output, Mapping):
            outline = ChapterOutline.model_validate(output)
        elif isinstance(output, str):
            outline = ChapterOutline.model_validate_json(output)
        else:
            raise ValueError("Expected a structured outline.")
    except (ValidationError, ValueError, TypeError) as error:
        raise InvalidExtractionOutputError(
            "The extraction service returned an invalid outline. Please try another image."
        ) from error

    if not outline.topics:
        raise NoReadableTopicsError(
            "No readable topics were found in this image. Try a clearer, closer photo."
        )
    return outline


def extract_outline(image: PreparedImage) -> ChapterOutline:
    try:
        model = get_gemini_chat_model().with_structured_output(ChapterOutline)
    except RuntimeError as error:
        raise MissingGeminiKeyError(
            "Gemini is not configured. Set GEMINI_API_KEY before extracting an outline."
        ) from error

    encoded_image = base64.b64encode(image.data).decode("ascii")
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Extract the visible chapter outline from this image."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{image.mime_type};base64,{encoded_image}"},
            },
        ]
    )

    try:
        output = model.invoke(
            [
                SystemMessage(content=OUTLINE_EXTRACTION_SYSTEM_PROMPT),
                message,
            ]
        )
    except Exception as error:
        error_name = type(error).__name__.lower()
        logger.error("Gemini outline extraction failed (%s).", type(error).__name__)
        status_code = getattr(error, "status_code", None)
        if status_code is None:
            status_code = getattr(error, "code", None)
        is_rate_limited = isinstance(status_code, Integral) and status_code == 429
        if is_rate_limited or any(
            term in error_name for term in ("resourceexhausted", "ratelimit", "toomanyrequests")
        ):
            raise GeminiRateLimitError(
                "Gemini's request limit was reached. Please wait and try again."
            ) from error
        raise GeminiUnavailableError(
            "Gemini is temporarily unavailable. Please try again later."
        ) from error

    return parse_outline_output(output)
