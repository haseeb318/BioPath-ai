from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app.api import outline_routes
from app.core.config import get_settings
from app.database.connection import create_database_engine, get_db, init_db
from app.main import app
from app.schemas.outline import ChapterOutline, OutlineExtractionResponse
from app.services.image_processing import (
    MAX_IMAGE_DIMENSION,
    MAX_UPLOAD_BYTES,
    PreparedImage,
    process_uploaded_image,
)
from app.services.outline_extraction import (
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiRequestError,
    GeminiUnavailableError,
    InvalidExtractionOutputError,
    MissingGeminiKeyError,
    NoReadableTopicsError,
    extract_outline,
    parse_outline_output,
)


def make_png(width: int = 120, height: int = 80) -> bytes:
    image = Image.new("RGB", (width, height), color="white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def client(tmp_path):
    test_engine = create_database_engine(f"sqlite:///{tmp_path / 'outlines.db'}")
    init_db(test_engine)
    test_sessions = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)

    def override_get_db():
        session = test_sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    test_engine.dispose()


def test_valid_image_upload_returns_mocked_extraction(client, monkeypatch) -> None:
    expected = ChapterOutline(
        chapter_title="Cell Biology",
        subject="Biology",
        topics=[{"title": "Cell structure", "subtopics": ["Nucleus"], "section_number": "1.1"}],
    )
    observed_images = []

    def fake_extract(image: PreparedImage) -> ChapterOutline:
        observed_images.append(image)
        return expected

    monkeypatch.setattr(outline_routes, "extract_outline", fake_extract)
    response = client.post(
        "/api/v1/outline/extract",
        files={"file": ("outline.png", make_png(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["chapter_title"] == "Cell Biology"
    assert observed_images[0].mime_type == "image/png"


def test_missing_image_is_rejected(client) -> None:
    response = client.post("/api/v1/outline/extract")

    assert response.status_code == 400
    assert "Upload" in response.json()["detail"]


def test_invalid_file_type_is_rejected(client) -> None:
    response = client.post(
        "/api/v1/outline/extract",
        files={"file": ("outline.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415


def test_extension_and_mime_must_match(client) -> None:
    response = client.post(
        "/api/v1/outline/extract",
        files={"file": ("outline.jpg", make_png(), "image/png")},
    )

    assert response.status_code == 415


def test_oversized_upload_is_rejected(client) -> None:
    response = client.post(
        "/api/v1/outline/extract",
        files={"file": ("outline.png", b"x" * (MAX_UPLOAD_BYTES + 1), "image/png")},
    )

    assert response.status_code == 413


def test_corrupt_image_is_rejected(client) -> None:
    response = client.post(
        "/api/v1/outline/extract",
        files={"file": ("outline.png", b"not a real png", "image/png")},
    )

    assert response.status_code == 400
    assert "readable image" in response.json()["detail"]


def test_preprocessing_resizes_and_converts_to_png() -> None:
    processed = process_uploaded_image(make_png(4_000, 2_000), "outline.png", "image/png")
    with Image.open(BytesIO(processed.data)) as image:
        assert image.format == "PNG"
        assert max(image.size) == MAX_IMAGE_DIMENSION
        assert image.size == (3_000, 1_500)


def test_schema_rejects_out_of_range_confidence() -> None:
    with pytest.raises(ValidationError):
        ChapterOutline(topics=[{"title": "Cells", "confidence": 1.5}])


def test_current_gemini_model_defaults(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)

    settings = get_settings()

    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_fallback_model == "gemini-3.6-flash"


def test_extraction_response_parsing_validates_and_rejects_empty_results() -> None:
    result = parse_outline_output(
        {
            "chapter_title": None,
            "topics": [{"title": "Visible section", "subtopics": []}],
        }
    )
    assert result.chapter_title is None

    with pytest.raises(NoReadableTopicsError):
        parse_outline_output({"topics": [], "unreadable_text": ["blurred heading"]})

    with pytest.raises(InvalidExtractionOutputError):
        parse_outline_output({"topics": [{"title": "x" * 301}]})


def test_gemini_model_is_called_lazily_with_image_and_returns_validated_outline(monkeypatch) -> None:
    import app.services.outline_extraction as extraction

    class FakeModel:
        def with_structured_output(self, schema):
            assert schema is OutlineExtractionResponse
            return self

        def invoke(self, messages):
            image_block = messages[1].content[1]
            assert image_block["type"] == "image_url"
            assert image_block["image_url"]["url"].startswith("data:image/png;base64,")
            return OutlineExtractionResponse(
                chapter_title="Cell Biology",
                subject="Biology",
                topics=[
                    {
                        "title": "Cell structure",
                        "subtopics": ["Nucleus"],
                        "section_number": "1.1",
                        "needs_review": False,
                    }
                ],
                unreadable_text=[],
                extraction_notes=[],
            )

    monkeypatch.setattr(
        extraction,
        "get_gemini_chat_model_candidates",
        lambda: (("gemini-3.5-flash-lite", FakeModel()),),
    )
    outline = extract_outline(PreparedImage(data=b"image bytes", mime_type="image/png"))

    assert outline.chapter_title == "Cell Biology"
    assert outline.topics[0].title == "Cell structure"
    assert outline.topics[0].confidence is None


def test_gemini_output_schema_avoids_provider_constraint_limits() -> None:
    schema = OutlineExtractionResponse.model_json_schema()
    schema_text = str(schema)

    assert "maxItems" not in schema_text
    assert "maxLength" not in schema_text
    assert "minimum" not in schema_text
    assert "maximum" not in schema_text


def test_gemini_errors_are_mapped_without_exposing_provider_details(monkeypatch) -> None:
    import app.services.outline_extraction as extraction

    monkeypatch.setattr(
        extraction,
        "get_gemini_chat_model_candidates",
        lambda: (_ for _ in ()).throw(RuntimeError("missing key")),
    )
    with pytest.raises(MissingGeminiKeyError):
        extract_outline(PreparedImage(data=b"image", mime_type="image/png"))

    class FakeModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            class ResourceExhausted(Exception):
                pass

            raise ResourceExhausted("private provider response")

    monkeypatch.setattr(
        extraction,
        "get_gemini_chat_model_candidates",
        lambda: (("gemini-3.5-flash-lite", FakeModel()),),
    )
    with pytest.raises(GeminiRateLimitError):
        extract_outline(PreparedImage(data=b"image", mime_type="image/png"))


def test_unavailable_primary_retries_then_uses_fallback(monkeypatch) -> None:
    import app.services.outline_extraction as extraction

    delays = []
    primary_attempts = []

    class ServiceUnavailable(Exception):
        status_code = 503

    class PrimaryModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            primary_attempts.append(True)
            raise ServiceUnavailable("temporarily unavailable")

    class FallbackModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return {
                "chapter_title": "Cell Biology",
                "topics": [{"title": "Cells", "subtopics": []}],
            }

    monkeypatch.setattr(
        extraction,
        "get_gemini_chat_model_candidates",
        lambda: (
            ("gemini-3.5-flash-lite", PrimaryModel()),
            ("gemini-3.6-flash", FallbackModel()),
        ),
    )
    monkeypatch.setattr(extraction.time, "sleep", delays.append)

    result = extract_outline(PreparedImage(data=b"image", mime_type="image/png"))

    assert result.chapter_title == "Cell Biology"
    assert len(primary_attempts) == 4
    assert delays == [2, 4, 8]


def test_missing_primary_model_tries_fallback_without_retries(monkeypatch) -> None:
    import app.services.outline_extraction as extraction

    delays = []

    class GoogleModelNotFoundError(Exception):
        pass

    class PrimaryModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise GoogleModelNotFoundError("model not found")

    class FallbackModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return {"topics": [{"title": "Cell structure"}]}

    monkeypatch.setattr(
        extraction,
        "get_gemini_chat_model_candidates",
        lambda: (
            ("gemini-3.5-flash-lite", PrimaryModel()),
            ("gemini-3.6-flash", FallbackModel()),
        ),
    )
    monkeypatch.setattr(extraction.time, "sleep", delays.append)

    result = extract_outline(PreparedImage(data=b"image", mime_type="image/png"))

    assert result.topics[0].title == "Cell structure"
    assert delays == []


@pytest.mark.parametrize(
    ("provider_status", "expected_error"),
    [
        (400, GeminiRequestError),
        (401, GeminiConfigurationError),
        (403, GeminiConfigurationError),
        (404, GeminiConfigurationError),
        (503, GeminiUnavailableError),
    ],
)
def test_provider_status_maps_to_actionable_safe_error(provider_status, expected_error) -> None:
    from app.services.outline_extraction import _describe_provider_error

    error = Exception("provider detail must not be sent to the client")
    error.status_code = provider_status

    mapped = _describe_provider_error(error)

    assert isinstance(mapped, expected_error)
    assert "provider detail" not in str(mapped)


def test_provider_diagnostic_extracts_status_and_redacts_secrets() -> None:
    from app.services.outline_extraction import _provider_status_code, _safe_error_message

    api_key = "AIza" + "A" * 35
    image_data = "A" * 220

    class GoogleInvalidRequestError(Exception):
        pass

    error = GoogleInvalidRequestError(
        f"Error calling model (INVALID_ARGUMENT): bad schema; key={api_key}; "
        f"Bearer secret-token data:image/png;base64,{image_data}"
    )

    assert _provider_status_code(error) == 400
    safe_message = _safe_error_message(error)
    assert "bad schema" in safe_message
    assert api_key not in safe_message
    assert image_data not in safe_message
    assert "secret-token" not in safe_message


def test_confirmed_edited_outline_persists_and_can_be_retrieved(client) -> None:
    edited = {
        "chapter_title": "Edited chapter",
        "subject": "Biology",
        "topics": [
            {
                "title": "Edited topic",
                "subtopics": ["Student-added subtopic"],
                "section_number": "2.1",
                "needs_review": False,
            }
        ],
        "unreadable_text": [],
        "extraction_notes": [],
    }

    saved_response = client.post("/api/v1/outline/confirm", json=edited)

    assert saved_response.status_code == 201
    saved = saved_response.json()
    assert saved["confirmed"] is True
    assert saved["outline"]["topics"][0]["title"] == "Edited topic"
    assert saved["outline"]["topics"][0]["subtopics"] == ["Student-added subtopic"]

    retrieved_response = client.get(f"/api/v1/outline/{saved['id']}")
    assert retrieved_response.status_code == 200
    assert retrieved_response.json()["outline"] == saved["outline"]


def test_outline_without_topics_cannot_be_confirmed(client) -> None:
    response = client.post(
        "/api/v1/outline/confirm",
        json={"chapter_title": "Empty", "topics": []},
    )

    assert response.status_code == 422
