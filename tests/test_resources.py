import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.agents import resource_research as workflow
from app.database.connection import create_database_engine, get_db, init_db
from app.database.models import (
    LearningResourceRecord,
    ResourceSearchCache,
    SavedChapterOutline,
    TopicResearchRecord,
)
from app.main import app
from app.schemas.resources import (
    Difficulty,
    EvaluationStatus,
    LearningResource,
    ResearchStatus,
    ResourceEvaluation,
    ResourceType,
    SourceTrustLevel,
    VerificationStatus,
)
from app.services.resource_evaluation import (
    ResourceEvaluationError,
    evaluate_resource_content,
    parse_resource_evaluation,
)
from app.services.resource_ids import topic_resource_id
from app.services.resource_ranking import rank_topic_resources
from app.services.resource_search import (
    build_topic_query,
    is_trusted_domain,
    normalize_query,
    parse_tavily_results,
    query_cache_key,
    search_tavily,
)
from app.services.resource_verification import (
    extract_page_text,
    normalize_url,
    verify_resource_url,
)


@pytest.fixture
def resource_db(tmp_path):
    database_path = tmp_path / "resources.db"
    test_engine = create_database_engine(f"sqlite:///{database_path}")
    init_db(test_engine)
    sessions = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    session = sessions()
    session.add(
        SavedChapterOutline(
            id=41,
            chapter_title="Cell Biology",
            subject="Biology",
            confirmed=True,
            outline_data={
                "chapter_title": "Cell Biology",
                "subject": "Biology",
                "confirmed": True,
                "topics": [
                    {
                        "title": "Cellular respiration",
                        "subtopics": ["Glycolysis", "Krebs cycle"],
                    },
                    {"title": "Cell structure", "subtopics": ["Nucleus"]},
                ],
                "curriculum": {
                    "ordered_topics": ["Cellular respiration", "Cell structure"],
                    "dependencies": [
                        {
                            "topic": "Cellular respiration",
                            "prerequisites": ["Cell structure"],
                            "learning_objective": "Understand respiration.",
                        },
                        {
                            "topic": "Cell structure",
                            "prerequisites": [],
                            "learning_objective": "Understand cell structure.",
                        },
                    ],
                },
            },
        )
    )
    session.commit()
    yield session, test_engine, database_path
    session.close()
    test_engine.dispose()


@pytest.fixture
def client(resource_db):
    session, test_engine, _ = resource_db

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _candidate(
    resource_id: str,
    topic_id: str,
    *,
    status: VerificationStatus = VerificationStatus.VERIFIED_ACCESSIBLE,
    evaluation_status: EvaluationStatus = EvaluationStatus.EVALUATED,
    score: float = 85,
    domain: str = "khanacademy.org",
    resource_type: ResourceType = ResourceType.ARTICLE,
) -> LearningResource:
    return LearningResource(
        resource_id=resource_id,
        curriculum_id=41,
        topic_id=topic_id,
        title=f"Resource {resource_id}",
        url=f"https://{domain}/{resource_id}",
        final_url=f"https://{domain}/{resource_id}",
        domain=domain,
        description="A textbook-level explanation.",
        resource_type=resource_type,
        difficulty=Difficulty.BEGINNER,
        relevance_score=score if evaluation_status == EvaluationStatus.EVALUATED else None,
        topic_coverage=["Glycolysis"],
        evaluation_explanation="The page explains this topic.",
        suitable_for_learning=True,
        verification_status=status,
        source_trust_level=(
            SourceTrustLevel.TRUSTED_DOMAIN_LIST
            if domain.endswith("khanacademy.org")
            else SourceTrustLevel.OTHER_DOMAIN
        ),
        evaluation_status=evaluation_status,
    )


def _successful_search(_query: str):
    from app.services.resource_search import SearchCandidate

    return [
        SearchCandidate(
            title="Cellular respiration overview",
            url="https://khanacademy.org/science/biology/cellular-respiration",
            snippet="Glycolysis and ATP.",
            source_domain="khanacademy.org",
        )
    ]


def test_curriculum_retrieval_uses_confirmed_phase3_outline(resource_db) -> None:
    session, _, _ = resource_db

    loaded = workflow.load_confirmed_curriculum(
        {"curriculum_id": 41, "db": session}
    )

    assert loaded["chapter_title"] == "Cell Biology"
    assert loaded["curriculum_topics"][0]["title"] == "Cellular respiration"
    assert loaded["curriculum_topics"][0]["subtopics"] == ["Glycolysis", "Krebs cycle"]
    assert loaded["curriculum_topics"][0]["prerequisites"] == ["Cell structure"]
    assert loaded["curriculum_topics"][0]["topic_id"] == topic_resource_id(
        41, "Cellular respiration"
    )


def test_unconfirmed_or_missing_curriculum_is_rejected(resource_db) -> None:
    session, _, _ = resource_db
    with pytest.raises(workflow.CurriculumNotFoundError):
        workflow.load_confirmed_curriculum({"curriculum_id": 404, "db": session})

    record = session.get(SavedChapterOutline, 41)
    record.outline_data = {"topics": [{"title": "Unplanned"}]}
    session.commit()
    with pytest.raises(workflow.CurriculumNotReadyError):
        workflow.load_confirmed_curriculum({"curriculum_id": 41, "db": session})


def test_search_query_includes_topic_subtopics_and_prerequisite() -> None:
    query = build_topic_query(
        "Cellular respiration",
        ["Glycolysis", "Krebs cycle"],
        ["Cell structure"],
    )
    assert "Cellular respiration" in query
    assert "Glycolysis" in query
    assert "Krebs cycle" in query
    assert "Cell structure" in query
    assert query_cache_key(query) == query_cache_key(normalize_query(query))


def test_tavily_response_parsing_deduplicates_exact_urls() -> None:
    candidates = parse_tavily_results(
        {
            "results": [
                {
                    "title": "Page",
                    "url": "https://openstax.org/books/biology",
                    "content": "Relevant educational page.",
                    "published_date": "2026-01-01",
                },
                {
                    "title": "Duplicate",
                    "url": "https://openstax.org/books/biology",
                    "content": "Duplicate",
                },
                {"title": "Missing URL", "content": "Not a resource"},
            ]
        }
    )

    assert len(candidates) == 1
    assert candidates[0].source_domain == "openstax.org"
    assert candidates[0].published_date == "2026-01-01"


def test_url_normalization_and_invalid_url_rejection() -> None:
    assert normalize_url(
        "HTTPS://www.KhanAcademy.org/course/?utm_source=test&lesson=4#top"
    ) == "https://www.khanacademy.org/course/?lesson=4"
    for invalid_url in (
        "javascript:alert(1)",
        "ftp://example.org/file",
        "https://user:pass@example.org",
        "not a url",
    ):
        with pytest.raises(ValueError):
            normalize_url(invalid_url)


def test_domain_trust_matching_does_not_match_suffix_lookalikes() -> None:
    assert is_trusted_domain("www.khanacademy.org", ("khanacademy.org",))
    assert is_trusted_domain("biology.university.edu", ())
    assert not is_trusted_domain("khanacademy.org.example.com", ("khanacademy.org",))
    assert not is_trusted_domain("khanacademy.org", ())


def test_page_text_extraction_skips_navigation_and_scripts() -> None:
    text = extract_page_text(
        "<html><head><title>Biology</title><script>hidden data</script></head>"
        "<body><nav>menu words</nav><h1>Cell Respiration</h1>"
        "<p>Glycolysis converts glucose.</p><footer>footer words</footer></body></html>"
    )
    assert "Cell Respiration" in text
    assert "Glycolysis converts glucose." in text
    assert "hidden data" not in text
    assert "menu words" not in text
    assert "footer words" not in text


def _mock_http_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_url_verification_follows_redirects_and_records_final_url(monkeypatch) -> None:
    import app.services.resource_verification as verification

    monkeypatch.setattr(verification, "_assert_public_host", lambda _host: None)

    def handler(request):
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/final"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<h1>Verified page</h1><p>Learning text</p>",
        )

    with _mock_http_client(handler) as client:
        page = verify_resource_url("https://example.org/start", client)

    assert page.status == VerificationStatus.REDIRECTED
    assert page.final_url == "https://example.org/final"
    assert "Verified page" in extract_page_text(page.page_html)


@pytest.mark.parametrize(
    ("status_code", "expected_status"),
    [
        (401, VerificationStatus.BLOCKED),
        (403, VerificationStatus.BLOCKED),
        (429, VerificationStatus.BLOCKED),
        (404, VerificationStatus.NOT_FOUND),
        (503, VerificationStatus.SERVER_ERROR),
    ],
)
def test_url_verification_classifies_http_statuses(
    monkeypatch,
    status_code,
    expected_status,
) -> None:
    import app.services.resource_verification as verification

    monkeypatch.setattr(verification, "_assert_public_host", lambda _host: None)
    with _mock_http_client(lambda _request: httpx.Response(status_code)) as client:
        result = verify_resource_url("https://example.org/page", client)
    assert result.status == expected_status


def test_url_verification_classifies_timeout_and_redirect_loop(monkeypatch) -> None:
    import app.services.resource_verification as verification

    monkeypatch.setattr(verification, "_assert_public_host", lambda _host: None)

    def timeout(_request):
        raise httpx.ConnectTimeout("timeout")

    with _mock_http_client(timeout) as client:
        timed_out = verify_resource_url("https://example.org/page", client)
    assert timed_out.status == VerificationStatus.TIMEOUT

    with _mock_http_client(
        lambda _request: httpx.Response(302, headers={"Location": "/loop"})
    ) as client:
        loop = verify_resource_url("https://example.org/loop", client)
    assert loop.status == VerificationStatus.BLOCKED
    assert "loop" in (loop.note or "").lower()


def test_evaluation_parsing_filters_unknown_coverage_and_validates() -> None:
    evaluation = parse_resource_evaluation(
        {
            "relevance_score": 82,
            "topic_coverage": ["glycolysis", "a made-up subtopic"],
            "difficulty": "Beginner",
            "resource_type": "Tutorial",
            "explanation": "The accessible page covers glycolysis.",
            "suitable_for_learning": True,
            "scientific_accuracy_indicators": ["Cites a biology textbook."],
            "limitations": [],
        },
        ["Glycolysis", "Krebs cycle"],
    )
    assert evaluation.topic_coverage == ["Glycolysis"]
    assert evaluation.scientific_accuracy_indicators == ["Cites a biology textbook."]
    with pytest.raises(ResourceEvaluationError):
        parse_resource_evaluation({"relevance_score": 1000}, ["Glycolysis"])


def test_gemini_evaluator_receives_page_text_and_uses_structured_schema(monkeypatch) -> None:
    import app.services.resource_evaluation as evaluation_service

    class FakeModel:
        def with_structured_output(self, schema):
            from app.schemas.resources import ResourceEvaluationResponse

            assert schema is ResourceEvaluationResponse
            return self

        def invoke(self, messages):
            prompt_text = messages[1].content
            assert "Verified page paragraph" in prompt_text
            assert "Search snippet should not be sent" not in prompt_text
            return {
                "relevance_score": 81,
                "topic_coverage": ["Glycolysis"],
                "difficulty": "Beginner",
                "resource_type": "Article",
                "explanation": "The page explains glycolysis.",
                "suitable_for_learning": True,
                "scientific_accuracy_indicators": ["References scientific sources."],
                "limitations": [],
            }

    monkeypatch.setattr(
        evaluation_service,
        "get_gemini_chat_model_candidates",
        lambda: (("gemini-3.5-flash-lite", FakeModel()),),
    )
    result = evaluate_resource_content(
        "Cellular respiration",
        ["Glycolysis"],
        "Verified page paragraph.",
    )

    assert result.topic_coverage == ["Glycolysis"]
    assert result.relevance_score == 81


def test_gemini_evaluator_uses_fallback_for_unavailable_primary(monkeypatch) -> None:
    import app.services.resource_evaluation as evaluation_service

    class ServiceUnavailable(Exception):
        status_code = 503

    class PrimaryModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise ServiceUnavailable("unavailable")

    class FallbackModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return {
                "relevance_score": 70,
                "topic_coverage": [],
                "difficulty": "Unknown",
                "resource_type": "Other",
                "explanation": "Some relevant content is present.",
                "suitable_for_learning": True,
                "scientific_accuracy_indicators": [],
                "limitations": [],
            }

    monkeypatch.setattr(
        evaluation_service,
        "get_gemini_chat_model_candidates",
        lambda: (
            ("primary", PrimaryModel()),
            ("fallback", FallbackModel()),
        ),
    )
    assert evaluate_resource_content("Cells", [], "Page text.").relevance_score == 70


def test_gemini_evaluator_reports_rate_limit_without_fabricating_data(monkeypatch) -> None:
    import app.services.resource_evaluation as evaluation_service

    class RateLimitError(Exception):
        status_code = 429

    class FakeModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise RateLimitError("quota details")

    monkeypatch.setattr(
        evaluation_service,
        "get_gemini_chat_model_candidates",
        lambda: (("primary", FakeModel()),),
    )
    with pytest.raises(ResourceEvaluationError, match="request limit"):
        evaluate_resource_content("Cells", [], "Page text.")


def test_resource_ranking_is_transparent_diverse_and_caps_at_three() -> None:
    topic_id = topic_resource_id(41, "Cellular respiration")
    resources = [
        _candidate(
            str(index),
            topic_id,
            score=90 - index,
            resource_type=(ResourceType.VIDEO if index == 1 else ResourceType.ARTICLE),
        )
        for index in range(5)
    ]
    resources.append(
        _candidate(
            "blocked",
            topic_id,
            status=VerificationStatus.BLOCKED,
            evaluation_status=EvaluationStatus.NOT_EVALUATED,
        )
    )

    ranked = rank_topic_resources(
        topic_id,
        "Cellular respiration",
        resources,
        ResearchStatus.COMPLETED,
    )

    assert len(ranked.resources) == 3
    assert len(ranked.unverified_resources) == 1
    assert ranked.unverified_resources[0].verification_status == VerificationStatus.BLOCKED


def test_research_graph_saves_resources_and_cache_and_is_retrievable(
    resource_db,
    monkeypatch,
) -> None:
    session, _, database_path = resource_db
    import app.agents.resource_research as graph

    monkeypatch.setattr(graph, "search_tavily", _successful_search)
    monkeypatch.setattr(
        graph,
        "verify_resource_url",
        lambda url: workflow.VerifiedPage(
            url,
            url,
            "khanacademy.org",
            VerificationStatus.VERIFIED_ACCESSIBLE,
            "<html><body><p>Cellular respiration glycolysis ATP biology</p></body></html>",
        ),
    )
    monkeypatch.setattr(
        graph,
        "evaluate_resource_content",
        lambda *_args: ResourceEvaluation(
            relevance_score=90,
            topic_coverage=["Glycolysis"],
            difficulty=Difficulty.BEGINNER,
            resource_type=ResourceType.TUTORIAL,
            explanation="It teaches glycolysis.",
            suitable_for_learning=True,
        ),
    )

    result = workflow.run_resource_research(41, session)
    assert result["chapter_title"] == "Cell Biology"
    assert len(result["topic_results"]) == 2
    assert result["topic_results"][0]["resources"][0]["title"] == "Cellular respiration overview"
    assert session.scalar(select(ResourceSearchCache)) is not None
    assert session.scalar(select(LearningResourceRecord)) is not None

    session.commit()
    session.close()
    reopened_engine = create_database_engine(f"sqlite:///{database_path}")
    try:
        new_session = sessionmaker(bind=reopened_engine)()
        stored = new_session.scalar(select(LearningResourceRecord))
        assert stored is not None
        assert stored.evaluation_explanation == "It teaches glycolysis."
        assert new_session.scalar(select(TopicResearchRecord)) is not None
        new_session.close()
    finally:
        reopened_engine.dispose()


def test_cached_search_avoids_second_tavily_call(resource_db, monkeypatch) -> None:
    session, _, _ = resource_db
    import app.agents.resource_research as graph

    calls = []
    evaluation_calls = []

    def search(query):
        calls.append(query)
        return _successful_search(query)

    monkeypatch.setattr(graph, "search_tavily", search)
    monkeypatch.setattr(
        graph,
        "verify_resource_url",
        lambda url: workflow.VerifiedPage(
            url,
            url,
            "khanacademy.org",
            VerificationStatus.VERIFIED_ACCESSIBLE,
            "<html><body><p>Cell biology educational text.</p></body></html>",
        ),
    )
    monkeypatch.setattr(
        graph,
        "evaluate_resource_content",
        lambda *_args: (
            evaluation_calls.append(True)
            or ResourceEvaluation(
                relevance_score=80,
                topic_coverage=["Glycolysis"],
                difficulty=Difficulty.BEGINNER,
                resource_type=ResourceType.TUTORIAL,
                explanation="Useful page.",
                suitable_for_learning=True,
            )
        ),
    )
    workflow.run_resource_research(41, session)
    workflow.run_resource_research(41, session)

    assert len(calls) == 2
    assert len(evaluation_calls) == 2
    assert session.scalar(select(ResourceSearchCache)) is not None


def test_cached_search_reuses_evaluation_for_unrecommended_pages(resource_db, monkeypatch) -> None:
    session, _, _ = resource_db
    import app.agents.resource_research as graph

    evaluation_calls = []
    monkeypatch.setattr(graph, "search_tavily", _successful_search)
    monkeypatch.setattr(
        graph,
        "verify_resource_url",
        lambda url: workflow.VerifiedPage(
            url,
            url,
            "khanacademy.org",
            VerificationStatus.VERIFIED_ACCESSIBLE,
            "<html><body><p>Cell biology educational text.</p></body></html>",
        ),
    )
    monkeypatch.setattr(
        graph,
        "evaluate_resource_content",
        lambda *_args: (
            evaluation_calls.append(True)
            or ResourceEvaluation(
                relevance_score=20,
                topic_coverage=[],
                difficulty=Difficulty.UNKNOWN,
                resource_type=ResourceType.OTHER,
                explanation="The page does not cover the topic.",
                suitable_for_learning=False,
            )
        ),
    )

    workflow.run_resource_research(41, session)
    workflow.run_resource_research(41, session)

    assert len(evaluation_calls) == 2
    assert session.scalar(select(LearningResourceRecord)) is None


def test_partial_topic_search_failure_does_not_stop_successful_topics(
    resource_db,
    monkeypatch,
) -> None:
    session, _, _ = resource_db
    import app.agents.resource_research as graph
    from app.services.resource_search import ResourceSearchError

    def partial_search(query):
        if "cellular respiration" in query.casefold():
            raise ResourceSearchError("search failed for this topic")
        return _successful_search(query)

    monkeypatch.setattr(graph, "search_tavily", partial_search)
    monkeypatch.setattr(
        graph,
        "verify_resource_url",
        lambda url: workflow.VerifiedPage(
            url,
            url,
            "khanacademy.org",
            VerificationStatus.BLOCKED,
            note="blocked",
        ),
    )

    result = workflow.run_resource_research(41, session)

    statuses = {topic["topic_title"]: topic["research_status"] for topic in result["topic_results"]}
    assert statuses["Cellular respiration"] == ResearchStatus.FAILED.value
    assert statuses["Cell structure"] == ResearchStatus.PARTIAL.value
    assert session.scalar(select(TopicResearchRecord)) is not None


def test_research_and_retrieval_api_endpoints(client, resource_db, monkeypatch) -> None:
    session, _, _ = resource_db
    import app.agents.resource_research as graph

    monkeypatch.setattr(graph, "search_tavily", _successful_search)
    monkeypatch.setattr(
        graph,
        "verify_resource_url",
        lambda url: workflow.VerifiedPage(
            url, url, "khanacademy.org", VerificationStatus.BLOCKED, note="blocked"
        ),
    )

    missing = client.get("/api/v1/resources/curriculum/999")
    assert missing.status_code == 404
    not_ready = client.post("/api/v1/resources/research/999")
    assert not_ready.status_code == 404

    result = client.post("/api/v1/resources/research/41")
    assert result.status_code == 200
    assert result.json()["curriculum_id"] == 41
    topic_id = result.json()["topics"][0]["topic_id"]

    stored = client.get("/api/v1/resources/curriculum/41")
    topic = client.get(f"/api/v1/resources/topic/{topic_id}")
    refreshed = client.post("/api/v1/resources/refresh/41")

    assert stored.status_code == 200
    assert topic.status_code == 200
    assert refreshed.status_code == 200
    assert refreshed.json()["refreshed"] is True
    assert session.scalar(select(ResourceSearchCache)) is not None


def test_missing_tavily_key_returns_clear_error(resource_db, monkeypatch) -> None:
    from app.core.config import get_settings

    session, _, _ = resource_db
    settings = get_settings()
    monkeypatch.setattr(
        "app.services.resource_search.get_settings",
        lambda: settings.__class__(
            **{
                **settings.__dict__,
                "tavily_api_key": None,
            }
        ),
    )
    result = workflow.run_resource_research(41, session)
    assert all(
        topic["research_status"] == ResearchStatus.FAILED.value
        and "TAVILY_API_KEY is required" in topic["error"]
        and not topic["resources"]
        for topic in result["topic_results"]
    )


def test_candidate_normalization_deduplicates_tracking_variants(resource_db) -> None:
    session, _, _ = resource_db
    loaded = workflow.load_confirmed_curriculum(
        {"curriculum_id": 41, "db": session}
    )
    topic = loaded["curriculum_topics"][0]
    query = "cellular respiration"
    result = workflow.normalize_candidates(
        {
            "curriculum_topics": [topic],
            "topic_searches": {
                topic["topic_id"]: {
                    "candidates": [
                        {
                            "title": "Original",
                            "url": "https://example.org/page?utm_source=one",
                            "snippet": "",
                            "source_domain": "example.org",
                        },
                        {
                            "title": "Duplicate",
                            "url": "https://example.org/page",
                            "snippet": "",
                            "source_domain": "example.org",
                        },
                    ],
                    "invalid_candidate_count": 0,
                }
            },
        }
    )

    candidates = result["verified_candidates"][topic["topic_id"]]
    assert len(candidates) == 1
    assert candidates[0]["url"] == "https://example.org/page"


def test_tavily_search_uses_trusted_domains_as_preference(monkeypatch) -> None:
    import app.services.resource_search as search
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        search,
        "get_settings",
        lambda: settings.__class__(
            **{
                **settings.__dict__,
                "tavily_api_key": "test-key",
                "trusted_domains": ("khanacademy.org", "ncbi.nlm.nih.gov"),
            }
        ),
    )
    requests = []

    def fake_post(url, **kwargs):
        requests.append((url, kwargs))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Cell biology",
                        "url": "https://khanacademy.org/biology",
                        "content": "Cells and organelles.",
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(search.httpx, "post", fake_post)
    results = search_tavily("cell biology")

    assert results[0].title == "Cell biology"
    assert requests[0][1]["json"]["include_domains"] == [
        "khanacademy.org",
        "ncbi.nlm.nih.gov",
    ]
    assert requests[0][1]["json"]["include_domains_mode"] == "prefer"


def test_search_cache_key_ignores_whitespace_and_case() -> None:
    assert query_cache_key("  CELL biology  ") == query_cache_key("cell   biology")


def test_research_graph_is_registered_with_expected_nodes() -> None:
    node_names = set(workflow.resource_research_graph.get_graph().nodes)
    assert {
        "load_confirmed_curriculum",
        "prepare_topic_queries",
        "search_resources",
        "normalize_candidates",
        "verify_resource_urls",
        "extract_page_content",
        "evaluate_resource_quality",
        "rank_resources",
        "save_resources",
    }.issubset(node_names)
