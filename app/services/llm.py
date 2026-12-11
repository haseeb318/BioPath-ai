from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import get_settings


def _create_gemini_chat_model(model_name: str, api_key: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)


def get_gemini_chat_model(model_name: str | None = None) -> ChatGoogleGenerativeAI:
    """Create the configured Gemini model without making a network request."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required to use the Gemini model. "
            "Set it in your environment or in the project .env file."
        )

    return _create_gemini_chat_model(
        model_name or settings.gemini_model,
        settings.gemini_api_key,
    )


def get_gemini_chat_model_candidates() -> tuple[tuple[str, ChatGoogleGenerativeAI], ...]:
    """Build the primary and fallback Gemini models without making a network request."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required to use the Gemini model. "
            "Set it in your environment or in the project .env file."
        )

    model_names = dict.fromkeys((settings.gemini_model, settings.gemini_fallback_model))
    return tuple(
        (name, _create_gemini_chat_model(name, settings.gemini_api_key))
        for name in model_names
    )
