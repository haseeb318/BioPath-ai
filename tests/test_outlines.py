from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app.api import outline_routes
from app.database.connection import create_database_engine, get_db, init_db
from app.main import app
from app.schemas.outline import ChapterOutline
from app.services.image_processing import (
    MAX_IMAGE_DIMENSION,
    MAX_UPLOAD_BYTES,
    PreparedImage,
    process_uploaded_image,
)
from app.services.outline_extraction import (
    GeminiRateLimitError,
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
            assert schema is ChapterOutline
            return self

        def invoke(self, messages):
            image_block = messages[1].content[1]
            assert image_block["type"] == "image_url"
            assert image_block["image_url"]["url"].startswith("data:image/png;base64,")
            return {
                "chapter_title": "Cell Biology",
                "topics": [{"title": "Cell structure", "subtopics": ["Nucleus"]}],
            }

    monkeypatch.setattr(extraction, "get_gemini_chat_model", lambda: FakeModel())
    outline = extract_outline(PreparedImage(data=b"image bytes", mime_type="image/png"))

    assert outline.chapter_title == "Cell Biology"
    assert outline.topics[0].title == "Cell structure"


def test_gemini_errors_are_mapped_without_exposing_provider_details(monkeypatch) -> None:
    import app.services.outline_extraction as extraction

    monkeypatch.setattr(
        extraction,
        "get_gemini_chat_model",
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

    monkeypatch.setattr(extraction, "get_gemini_chat_model", lambda: FakeModel())
    with pytest.raises(GeminiRateLimitError):
        extract_outline(PreparedImage(data=b"image", mime_type="image/png"))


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
