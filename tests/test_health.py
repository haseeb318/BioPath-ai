import pytest
from fastapi.testclient import TestClient

from app.database.connection import create_database_engine, init_db
from app.main import app
from app.services.llm import get_gemini_chat_model


def test_application_starts_and_health_is_available() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_returns_project_information() -> None:
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert response.json()["name"] == "BioPath"


def test_database_initialization_succeeds(tmp_path) -> None:
    test_engine = create_database_engine(f"sqlite:///{tmp_path / 'test.db'}")
    try:
        init_db(test_engine)
    finally:
        test_engine.dispose()


def test_gemini_key_is_required_only_when_model_is_requested(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is required"):
        get_gemini_chat_model()
