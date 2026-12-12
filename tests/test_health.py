import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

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


def test_database_initialization_migrates_existing_resource_table(tmp_path) -> None:
    test_engine = create_database_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    try:
        with test_engine.begin() as connection:
            connection.execute(
                text("CREATE TABLE learning_resources (resource_id VARCHAR(64) PRIMARY KEY)")
            )
            connection.execute(
                text("INSERT INTO learning_resources (resource_id) VALUES ('legacy-resource')")
            )

        init_db(test_engine)

        with test_engine.connect() as connection:
            columns = {
                column["name"]
                for column in inspect(connection).get_columns("learning_resources")
            }
            legacy_id = connection.execute(
                text("SELECT resource_id FROM learning_resources")
            ).scalar_one()

        assert "scientific_accuracy_indicators" in columns
        assert "verification_note" in columns
        assert legacy_id == "legacy-resource"
    finally:
        test_engine.dispose()


def test_gemini_key_is_required_only_when_model_is_requested(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is required"):
        get_gemini_chat_model()
