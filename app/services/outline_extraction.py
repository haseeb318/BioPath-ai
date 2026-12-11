import base64
import logging
import re
from collections.abc import Mapping
from numbers import Integral
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.prompts.outline_extraction import OUTLINE_EXTRACTION_SYSTEM_PROMPT
from app.schemas.outline import ChapterOutline, OutlineExtractionResponse
from app.services.image_processing import PreparedImage
from app.services.llm import get_gemini_chat_model_candidates

logger = logging.getLogger("uvicorn.error")


class OutlineExtractionError(Exception):
    status_code = 502


class MissingGeminiKeyError(OutlineExtractionError):
    status_code = 503


class GeminiRateLimitError(OutlineExtractionError):
    status_code = 429


class GeminiConfigurationError(OutlineExtractionError):
    status_code = 502


class GeminiRequestError(OutlineExtractionError):
    status_code = 502


class GeminiUnavailableError(OutlineExtractionError):
    status_code = 503


class InvalidExtractionOutputError(OutlineExtractionError):
    status_code = 502


class NoReadableTopicsError(OutlineExtractionError):
    status_code = 422


RETRY_DELAYS_SECONDS = (2, 4, 8)


def _safe_error_message(error: Exception) -> str:
    message = str(error)
    message = re.sub(
        r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\s]+",
        "[image data redacted]",
        message,
        flags=re.IGNORECASE,
    )
    message = re.sub(r"AIza[0-9A-Za-z_-]{30,}", "[API key redacted]", message)
    message = re.sub(r"(?i)bearer\s+\S+", "Bearer [token redacted]", message)
    message = re.sub(r"[A-Za-z0-9+/]{200,}={0,2}", "[encoded data redacted]", message)
    return message[:500]


def _provider_status_code(error: Exception) -> int | None:
    for attribute in ("status_code", "code"):
        value = getattr(error, attribute, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                continue
        if isinstance(value, Integral):
            return int(value)
    description = f"{type(error).__name__} {error}".upper()
    status_names = {
        "INVALID_ARGUMENT": 400,
        "BAD_REQUEST": 400,
        "UNAUTHENTICATED": 401,
        "PERMISSION_DENIED": 403,
        "NOT_FOUND": 404,
        "RESOURCE_EXHAUSTED": 429,
        "UNAVAILABLE": 503,
    }
    for status_name, status_code in status_names.items():
        if status_name in description:
            return status_code
    status_match = re.search(r"\b(?:HTTP(?:\s+STATUS)?\s*|STATUS(?:_CODE)?\s*[:=]\s*|\()([45]\d\d)\b", description)
    if status_match:
        return int(status_match.group(1))
    return None


def _is_rate_limited(error: Exception) -> bool:
    description = f"{type(error).__name__} {error}".upper()
    error_name = type(error).__name__.lower()
    return _provider_status_code(error) == 429 or any(
        marker in description for marker in ("RESOURCE_EXHAUSTED", "RATE LIMIT", "TOO MANY REQUESTS")
    ) or any(
        marker in error_name for marker in ("resourceexhausted", "ratelimit", "toomanyrequests")
    )


def _is_unavailable(error: Exception) -> bool:
    description = f"{type(error).__name__} {error}".upper()
    status_code = _provider_status_code(error)
    return status_code in (502, 503, 504) or "UNAVAILABLE" in description


def _is_model_not_found(error: Exception) -> bool:
    description = f"{type(error).__name__} {error}".lower()
    return "modelnotfound" in description or "model not found" in description


def _describe_provider_error(error: Exception) -> OutlineExtractionError:
    status_code = _provider_status_code(error)
    if status_code == 404 or _is_model_not_found(error):
        return GeminiConfigurationError(
            "The configured Gemini model was not found or is unavailable to this API key. "
            "Check GEMINI_MODEL, GEMINI_FALLBACK_MODEL, and model access."
        )
    if status_code in (401, 403):
        return GeminiConfigurationError(
            "Gemini rejected the API key or account permissions. "
            "Check that the key is valid and Gemini API access is enabled."
        )
    if status_code == 400:
        return GeminiRequestError(
            "Gemini rejected the extraction request. Check the image format and model settings."
        )
    if _is_unavailable(error):
        return GeminiUnavailableError(
            "Gemini is unavailable on the configured and fallback models. Please try again later."
        )
    return GeminiRequestError(
        "Gemini rejected the extraction request. Check the API key, model access, "
        "image format, and the Uvicorn error log."
    )


def _invoke_with_retries(model: Any, messages: list[Any], model_name: str) -> Any:
    for attempt in range(len(RETRY_DELAYS_SECONDS) + 1):
        try:
            return model.invoke(messages)
        except Exception as error:
            if not _is_unavailable(error) or attempt == len(RETRY_DELAYS_SECONDS):
                raise

            delay = RETRY_DELAYS_SECONDS[attempt]
            logger.warning(
                "Gemini model %s unavailable (attempt %s/%s); retrying in %s seconds.",
                model_name,
                attempt + 1,
                len(RETRY_DELAYS_SECONDS) + 1,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError("Gemini retry loop ended unexpectedly.")


def parse_outline_output(output: Any) -> ChapterOutline:
    try:
        if isinstance(output, OutlineExtractionResponse):
            data = output.model_dump()
            data["chapter_title"] = data["chapter_title"].strip() or None
            data["subject"] = data["subject"].strip() or None
            for topic in data["topics"]:
                topic["section_number"] = topic["section_number"].strip() or None
            outline = ChapterOutline.model_validate(data)
        elif isinstance(output, ChapterOutline):
            outline = output
        elif isinstance(output, Mapping):
            if not output.get("chapter_title"):
                output = {**output, "chapter_title": None}
            if not output.get("subject"):
                output = {**output, "subject": None}
            if isinstance(output.get("topics"), list):
                output = {
                    **output,
                    "topics": [
                        {
                            **topic,
                            "section_number": topic.get("section_number") or None,
                        }
                        if isinstance(topic, Mapping)
                        else topic
                        for topic in output["topics"]
                    ],
                }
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
        model_candidates = get_gemini_chat_model_candidates()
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

    messages = [
        SystemMessage(content=OUTLINE_EXTRACTION_SYSTEM_PROMPT),
        message,
    ]

    for index, (model_name, candidate) in enumerate(model_candidates):
        model = candidate.with_structured_output(OutlineExtractionResponse)
        try:
            output = _invoke_with_retries(model, messages, model_name)
            break
        except Exception as error:
            if _is_rate_limited(error):
                logger.warning("Gemini model %s rejected the request due to rate limits.", model_name)
                raise GeminiRateLimitError(
                    "Gemini's request limit was reached. Please wait and try again."
                ) from error
            should_try_fallback = _is_unavailable(error) or _is_model_not_found(error)
            if should_try_fallback and index + 1 < len(model_candidates):
                logger.warning(
                    "Gemini model %s is unavailable (%s); trying fallback model %s.",
                    model_name,
                    type(error).__name__,
                    model_candidates[index + 1][0],
                )
                continue

            logger.error(
                "Gemini outline extraction failed for model %s (%s, status %s): %s",
                model_name,
                type(error).__name__,
                _provider_status_code(error),
                _safe_error_message(error),
            )
            mapped_error = _describe_provider_error(error)
            raise mapped_error from error

    return parse_outline_output(output)
