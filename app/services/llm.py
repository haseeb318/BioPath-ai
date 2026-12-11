from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import get_settings


def get_gemini_chat_model(model_name: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model without making a network request."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required to use the Gemini model. "
            "Set it in your environment or in the project .env file."
        )

    return ChatGoogleGenerativeAI(
        model=model_name or settings.gemini_model,
        google_api_key=settings.gemini_api_key,
    )
