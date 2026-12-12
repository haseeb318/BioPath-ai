from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, TypedDict
from urllib.parse import urlsplit

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import (
    LearningResourceRecord,
    ResourceSearchCache,
    SavedChapterOutline,
    TopicResearchRecord,
)
from app.schemas.resources import (
    Difficulty,
    EvaluationStatus,
    LearningResource,
    ResearchStatus,
    ResourceEvaluation,
    ResourceType,
    SourceTrustLevel,
    TopicResources,
    VerificationStatus,
)
from app.services.resource_evaluation import (
    ResourceEvaluationError,
    evaluate_resource_content,
)
from app.services.resource_ids import (
    resource_id_for_url,
    resource_url_hash,
    topic_resource_id,
)
from app.services.resource_ranking import rank_topic_resources
from app.services.resource_search import (
    ResourceSearchError,
    SearchCandidate,
    build_topic_query,
    is_trusted_domain,
    query_cache_key,
    search_tavily,
)
from app.services.resource_verification import (
    VerifiedPage,
    extract_page_text,
    normalize_url,
    verify_resource_url,
)

logger = logging.getLogger(__name__)
SEARCH_WORKERS = 3
VERIFY_WORKERS = 5
EVALUATION_WORKERS = 2
MAX_CANDIDATES_PER_TOPIC = 5


class ResourceResearchState(TypedDict, total=False):
    curriculum_id: int
    db: Session
    refresh: bool
    chapter_title: str | None
    curriculum_topics: list[dict[str, Any]]
    topic_searches: dict[str, dict[str, Any]]
    verified_candidates: dict[str, list[dict[str, Any]]]
    evaluations: dict[str, Any]
    topic_results: list[dict[str, Any]]


class CurriculumNotFoundError(Exception):
    pass


class CurriculumNotReadyError(Exception):
    pass


class ResourcePersistenceError(Exception):
    pass


def load_confirmed_curriculum(state: ResourceResearchState) -> dict[str, Any]:
    db = state["db"]
    record = db.scalar(
        select(SavedChapterOutline).where(
            SavedChapterOutline.id == state["curriculum_id"],
            SavedChapterOutline.confirmed.is_(True),
        )
    )
    if record is None:
        raise CurriculumNotFoundError("Confirmed curriculum was not found.")

    curriculum = record.outline_data.get("curriculum")
    outline_topics = record.outline_data.get("topics")
    if not isinstance(curriculum, dict) or not isinstance(outline_topics, list):
        raise CurriculumNotReadyError(
            "Generate a curriculum for this confirmed outline before researching resources."
        )

    dependency_lookup = {
        item.get("topic", "").casefold(): item.get("prerequisites", [])
        for item in curriculum.get("dependencies", [])
        if isinstance(item, dict) and isinstance(item.get("topic"), str)
    }
    topics: list[dict[str, Any]] = []
    seen: set[str] = set()
    topics_by_name = {
        topic.get("title", "").strip().casefold(): topic
        for topic in outline_topics
        if isinstance(topic, dict) and isinstance(topic.get("title"), str)
    }
    ordered_titles = [
        title
        for title in curriculum.get("ordered_topics", [])
        if isinstance(title, str)
    ]
    ordered_topics = [
        topics_by_name[title.casefold()]
        for title in ordered_titles
        if title.casefold() in topics_by_name
    ]
    ordered_names = {
        topic.get("title", "").strip().casefold()
        for topic in ordered_topics
    }
    ordered_topics.extend(
        topic
        for topic in outline_topics
        if isinstance(topic, dict)
        and isinstance(topic.get("title"), str)
        and topic["title"].strip().casefold() not in ordered_names
    )

    for outline_topic in ordered_topics:
        if not isinstance(outline_topic, dict):
            continue
        title = outline_topic.get("title")
        if not isinstance(title, str) or not title.strip():
            continue
        title = title.strip()
        normalized = title.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        topics.append(
            {
                "topic_id": topic_resource_id(record.id, title),
                "title": title,
                "subtopics": [
                    item
                    for item in outline_topic.get("subtopics", [])
                    if isinstance(item, str) and item.strip()
                ],
                "prerequisites": dependency_lookup.get(normalized, []),
            }
        )

    if not topics:
        raise CurriculumNotReadyError("The confirmed curriculum does not contain any topics.")
    return {
        "chapter_title": record.chapter_title,
        "curriculum_topics": topics,
    }


def prepare_topic_queries(state: ResourceResearchState) -> dict[str, Any]:
    searches: dict[str, dict[str, Any]] = {}
    for topic in state["curriculum_topics"]:
        query = build_topic_query(
            topic["title"],
            topic["subtopics"],
            topic["prerequisites"],
        )
        searches[topic["topic_id"]] = {
            "query": query,
            "query_hash": query_cache_key(query),
            "candidates": [],
            "error": None,
            "from_cache": False,
            "search_succeeded": False,
            "invalid_candidate_count": 0,
        }
    return {"topic_searches": searches}


def _cache_is_fresh(cached_at: datetime, ttl_hours: int) -> bool:
    if cached_at.tzinfo is None:
        cached_at = cached_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - cached_at <= timedelta(hours=ttl_hours)


def _candidate_to_dict(candidate: SearchCandidate) -> dict[str, Any]:
    return {
        "title": candidate.title,
        "url": candidate.url,
        "snippet": candidate.snippet,
        "source_domain": candidate.source_domain,
        "published_date": candidate.published_date,
    }


def _candidate_from_dict(candidate: dict[str, Any]) -> SearchCandidate:
    return SearchCandidate(
        title=str(candidate.get("title") or candidate.get("url") or "Untitled resource"),
        url=str(candidate.get("url") or ""),
        snippet=str(candidate.get("snippet") or ""),
        source_domain=str(candidate.get("source_domain") or ""),
        published_date=candidate.get("published_date"),
    )


def search_resources(state: ResourceResearchState) -> dict[str, Any]:
    db = state["db"]
    searches = state["topic_searches"]
    settings = get_settings()
    candidate_limit = min(settings.tavily_max_results, MAX_CANDIDATES_PER_TOPIC)
    to_search: dict[str, str] = {}

    for topic_id, item in searches.items():
        cached = None if state.get("refresh") else db.get(ResourceSearchCache, item["query_hash"])
        if cached and _cache_is_fresh(cached.fetched_at, settings.resource_cache_ttl_hours):
            item["candidates"] = cached.results[:candidate_limit]
            item["from_cache"] = True
            item["search_succeeded"] = True
        else:
            to_search[topic_id] = item["query"]

    with ThreadPoolExecutor(max_workers=SEARCH_WORKERS) as executor:
        future_to_topic = {
            executor.submit(search_tavily, query): topic_id
            for topic_id, query in to_search.items()
        }
        for future in as_completed(future_to_topic):
            topic_id = future_to_topic[future]
            item = searches[topic_id]
            try:
                results = future.result()
                item["candidates"] = [
                    _candidate_to_dict(candidate)
                    for candidate in results[:candidate_limit]
                ]
                item["search_succeeded"] = True
            except ResourceSearchError as error:
                item["error"] = str(error)
            except Exception as error:
                logger.warning(
                    "Resource search failed for a curriculum topic (%s).",
                    type(error).__name__,
                )
                item["error"] = "Search failed for this topic."

    now = datetime.now(timezone.utc)
    for topic_id, query in to_search.items():
        item = searches[topic_id]
        if not item["search_succeeded"]:
            continue
        cached = db.get(ResourceSearchCache, item["query_hash"])
        if cached is None:
            cached = ResourceSearchCache(
                query_hash=item["query_hash"],
                query=query,
                results=item["candidates"],
                fetched_at=now,
            )
            db.add(cached)
        else:
            cached.query = query
            cached.results = item["candidates"]
            cached.fetched_at = now

    try:
        db.commit()
    except Exception as error:
        db.rollback()
        raise ResourcePersistenceError("Search results could not be cached.") from error
    return {"topic_searches": searches}


def normalize_candidates(state: ResourceResearchState) -> dict[str, Any]:
    settings = get_settings()
    verified_candidates: dict[str, list[dict[str, Any]]] = {}
    for topic in state["curriculum_topics"]:
        topic_id = topic["topic_id"]
        search = state["topic_searches"][topic_id]
        normalized: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for candidate_data in search["candidates"]:
            candidate = _candidate_from_dict(candidate_data)
            cached_evaluations = candidate_data.get("_evaluation_by_topic")
            cached_evaluation = (
                cached_evaluations.get(topic_id)
                if isinstance(cached_evaluations, dict)
                else None
            )
            try:
                canonical_url = normalize_url(candidate.url)
                if canonical_url in seen_urls:
                    continue
                seen_urls.add(canonical_url)
                domain = urlsplit(canonical_url).hostname or candidate.source_domain
                domain = domain.lower().removeprefix("www.")
                normalized.append(
                    {
                        **_candidate_to_dict(candidate),
                        "url": canonical_url,
                        "resource_id": resource_id_for_url(topic_id, canonical_url),
                        "domain": domain,
                        "source_trust_level": (
                            SourceTrustLevel.TRUSTED_DOMAIN_LIST.value
                            if is_trusted_domain(domain, settings.trusted_domains)
                            else SourceTrustLevel.OTHER_DOMAIN.value
                        ),
                        "verification_status": VerificationStatus.NOT_CHECKED.value,
                        "final_url": None,
                        "page_text": "",
                        "verification_note": None,
                        "cached_evaluation": cached_evaluation,
                    }
                )
            except ValueError as error:
                logger.info("Excluded an invalid Tavily result URL (%s).", error)
                search["invalid_candidate_count"] += 1
        verified_candidates[topic_id] = normalized
    return {"verified_candidates": verified_candidates}


def verify_resource_urls(state: ResourceResearchState) -> dict[str, Any]:
    candidates_by_topic = state["verified_candidates"]
    jobs = [
        (topic_id, index, candidate["url"])
        for topic_id, candidates in candidates_by_topic.items()
        for index, candidate in enumerate(candidates)
        if candidate["verification_status"] != VerificationStatus.INVALID_URL.value
    ]

    with ThreadPoolExecutor(max_workers=VERIFY_WORKERS) as executor:
        futures = {
            executor.submit(verify_resource_url, url): (topic_id, index)
            for topic_id, index, url in jobs
        }
        for future in as_completed(futures):
            topic_id, index = futures[future]
            candidate = candidates_by_topic[topic_id][index]
            try:
                page: VerifiedPage = future.result()
                candidate.update(
                    {
                        "final_url": page.final_url,
                        "domain": page.domain or candidate["domain"],
                        "verification_status": page.status.value,
                        "page_html": page.page_html,
                        "page_text": "",
                        "verification_note": page.note,
                    }
                )
                settings = get_settings()
                candidate["source_trust_level"] = (
                    SourceTrustLevel.TRUSTED_DOMAIN_LIST.value
                    if is_trusted_domain(candidate["domain"], settings.trusted_domains)
                    else SourceTrustLevel.OTHER_DOMAIN.value
                )
            except Exception as error:
                logger.warning("Resource URL verification failed (%s).", type(error).__name__)
                candidate["verification_status"] = VerificationStatus.BLOCKED.value
                candidate["verification_note"] = "The page could not be checked automatically."
    return {"verified_candidates": candidates_by_topic}


def extract_page_content(state: ResourceResearchState) -> dict[str, Any]:
    candidates_by_topic = state["verified_candidates"]
    for candidates in candidates_by_topic.values():
        for candidate in candidates:
            page_html = candidate.pop("page_html", "")
            candidate["page_text"] = extract_page_text(page_html)
            if (
                candidate["verification_status"]
                in {
                    VerificationStatus.VERIFIED_ACCESSIBLE.value,
                    VerificationStatus.REDIRECTED.value,
                }
                and not candidate["page_text"]
            ):
                candidate["verification_note"] = (
                    "Page is accessible, but no readable HTML text was extracted."
                )
    return {"verified_candidates": candidates_by_topic}


def _evaluate_candidate(topic: dict[str, Any], candidate: dict[str, Any]) -> tuple[str, Any]:
    try:
        evaluation = evaluate_resource_content(
            topic["title"],
            topic["subtopics"],
            candidate["page_text"],
        )
        return candidate["resource_id"], evaluation
    except ResourceEvaluationError as error:
        return candidate["resource_id"], error
    except Exception as error:
        logger.warning("Resource evaluation failed (%s).", type(error).__name__)
        return candidate["resource_id"], ResourceEvaluationError(
            "The page could not be evaluated."
        )


def evaluate_resource_quality(state: ResourceResearchState) -> dict[str, Any]:
    topics_by_id = {topic["topic_id"]: topic for topic in state["curriculum_topics"]}
    settings = get_settings()
    jobs = [
        (topics_by_id[topic_id], candidate)
        for topic_id, candidates in state["verified_candidates"].items()
        for candidate in candidates
        if candidate["verification_status"]
        in {
            VerificationStatus.VERIFIED_ACCESSIBLE.value,
            VerificationStatus.REDIRECTED.value,
        }
        and candidate["page_text"]
    ]
    evaluations: dict[str, Any] = {}
    if not state.get("refresh"):
        for _, candidate in jobs:
            cached_evaluation = candidate.get("cached_evaluation")
            if not isinstance(cached_evaluation, dict):
                continue
            try:
                evaluations[candidate["resource_id"]] = ResourceEvaluation.model_validate(
                    cached_evaluation
                ).model_dump(mode="json")
            except ValidationError:
                candidate.pop("cached_evaluation", None)

        candidate_ids = [candidate["resource_id"] for _, candidate in jobs]
        if candidate_ids:
            existing_records = state["db"].scalars(
                select(LearningResourceRecord).where(
                    LearningResourceRecord.resource_id.in_(candidate_ids)
                )
            )
            for record in existing_records:
                if (
                    record.evaluation_status == EvaluationStatus.EVALUATED.value
                    and record.relevance_score is not None
                    and record.evaluation_explanation
                    and _cache_is_fresh(record.researched_at, settings.resource_cache_ttl_hours)
                ):
                    evaluations[record.resource_id] = ResourceEvaluation(
                        relevance_score=record.relevance_score,
                        topic_coverage=record.topic_coverage,
                        difficulty=record.difficulty,
                        resource_type=record.resource_type,
                        explanation=record.evaluation_explanation,
                        suitable_for_learning=bool(record.suitable_for_learning),
                        limitations=record.evaluation_notes,
                        scientific_accuracy_indicators=record.scientific_accuracy_indicators,
                    ).model_dump(mode="json")
        jobs = [
            (topic, candidate)
            for topic, candidate in jobs
            if candidate["resource_id"] not in evaluations
        ]

    with ThreadPoolExecutor(max_workers=EVALUATION_WORKERS) as executor:
        futures = {
            executor.submit(_evaluate_candidate, topic, candidate): candidate["resource_id"]
            for topic, candidate in jobs
        }
        for future in as_completed(futures):
            resource_key = futures[future]
            try:
                resource_id, result = future.result()
                evaluations[resource_id] = (
                    result.model_dump(mode="json")
                    if isinstance(result, ResourceEvaluation)
                    else {"error": str(result)}
                )
            except Exception as error:
                logger.warning("Resource evaluation worker failed (%s).", type(error).__name__)
                evaluations[resource_key] = {"error": "The page could not be evaluated."}

    cache_changed = False
    for topic_id, candidates in state["verified_candidates"].items():
        search = state["topic_searches"][topic_id]
        if not search["search_succeeded"]:
            continue
        cached_search = state["db"].get(ResourceSearchCache, search["query_hash"])
        if cached_search is None:
            continue
        evaluations_by_url = {
            candidate["url"]: evaluations[candidate["resource_id"]]
            for candidate in candidates
            if candidate["resource_id"] in evaluations
            and "error" not in evaluations[candidate["resource_id"]]
        }
        updated_results = []
        for result in cached_search.results:
            try:
                url = normalize_url(str(result.get("url", "")))
            except ValueError:
                updated_results.append(result)
                continue
            evaluation = evaluations_by_url.get(url)
            updated_results.append(
                {
                    **result,
                    "_evaluation_by_topic": {
                        **result.get("_evaluation_by_topic", {}),
                        topic_id: evaluation,
                    },
                }
                if evaluation
                else result
            )
        if updated_results != cached_search.results:
            cached_search.results = updated_results
            cache_changed = True
    if cache_changed:
        try:
            state["db"].commit()
        except Exception as error:
            state["db"].rollback()
            logger.warning(
                "Gemini evaluation cache could not be updated (%s).",
                type(error).__name__,
            )
    return {"evaluations": evaluations}


def _resource_from_candidate(
    curriculum_id: int,
    topic_id: str,
    candidate: dict[str, Any],
    evaluation_data: dict[str, Any] | None,
) -> LearningResource:
    notes: list[str] = []
    if evaluation_data and "error" in evaluation_data:
        notes.append(evaluation_data["error"])
        evaluation = None
    elif evaluation_data:
        evaluation = ResourceEvaluation.model_validate(evaluation_data)
    else:
        evaluation = None
    if evaluation and not evaluation.suitable_for_learning:
        notes.append("Gemini estimated this page is not suitable for this topic.")
    if evaluation and evaluation.limitations:
        notes.extend(evaluation.limitations)

    return LearningResource(
        resource_id=candidate["resource_id"],
        curriculum_id=curriculum_id,
        topic_id=topic_id,
        title=candidate["title"][:500] or candidate["url"],
        url=candidate["url"],
        final_url=candidate.get("final_url"),
        domain=candidate["domain"],
        description=candidate.get("snippet", "")[:1_000],
        resource_type=evaluation.resource_type if evaluation else ResourceType.UNKNOWN,
        difficulty=evaluation.difficulty if evaluation else Difficulty.UNKNOWN,
        relevance_score=evaluation.relevance_score if evaluation else None,
        topic_coverage=evaluation.topic_coverage if evaluation else [],
        scientific_accuracy_indicators=(
            evaluation.scientific_accuracy_indicators if evaluation else []
        ),
        evaluation_explanation=evaluation.explanation if evaluation else None,
        suitable_for_learning=evaluation.suitable_for_learning if evaluation else None,
        verification_status=VerificationStatus(candidate["verification_status"]),
        verification_note=candidate.get("verification_note"),
        source_trust_level=SourceTrustLevel(candidate["source_trust_level"]),
        evaluation_status=(
            EvaluationStatus.FAILED
            if evaluation_data and "error" in evaluation_data
            else EvaluationStatus.EVALUATED
            if evaluation
            else EvaluationStatus.NOT_EVALUATED
        ),
        evaluation_notes=notes,
    )


def rank_resources(state: ResourceResearchState) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for topic in state["curriculum_topics"]:
        topic_id = topic["topic_id"]
        search = state["topic_searches"][topic_id]
        resources = [
            _resource_from_candidate(
                state["curriculum_id"],
                topic_id,
                candidate,
                state.get("evaluations", {}).get(candidate["resource_id"]),
            )
            for candidate in state["verified_candidates"][topic_id]
        ]
        topic_failures = [
            resource
            for resource in resources
            if resource.evaluation_status == EvaluationStatus.FAILED
        ]
        inaccessible = [
            resource
            for resource in resources
            if resource.verification_status
            not in {
                VerificationStatus.VERIFIED_ACCESSIBLE,
                VerificationStatus.REDIRECTED,
            }
        ]
        unevaluated = [
            resource
            for resource in resources
            if resource.verification_status
            in {
                VerificationStatus.VERIFIED_ACCESSIBLE,
                VerificationStatus.REDIRECTED,
            }
            and resource.evaluation_status != EvaluationStatus.EVALUATED
        ]
        error = search["error"]
        if not error and search["invalid_candidate_count"]:
            error = (
                f"Excluded {search['invalid_candidate_count']} candidate URL(s) "
                "because they were invalid."
            )
        if not error and topic_failures:
            error = "Some accessible pages could not be evaluated."
        if not error and unevaluated:
            error = "Some accessible pages did not contain readable text and could not be evaluated."
        if not error and inaccessible:
            error = "Some candidate pages could not be verified or accessed."

        if not search["search_succeeded"]:
            status = ResearchStatus.FAILED
        elif error:
            status = ResearchStatus.PARTIAL
        elif search["from_cache"]:
            status = ResearchStatus.CACHED
        else:
            status = ResearchStatus.COMPLETED

        topic_result = rank_topic_resources(
            topic_id,
            topic["title"],
            resources,
            status,
            error,
        )
        results.append(
            {
                "topic_id": topic_id,
                "topic_title": topic["title"],
                "research_status": topic_result.research_status.value,
                "error": topic_result.error,
                "resources": [
                    resource.model_dump(mode="json")
                    for resource in topic_result.resources
                ],
                "unverified_resources": [
                    resource.model_dump(mode="json")
                    for resource in topic_result.unverified_resources
                ],
            }
        )
    return {"topic_results": results}


def save_resources(state: ResourceResearchState) -> dict[str, Any]:
    db = state["db"]
    now = datetime.now(timezone.utc)
    try:
        for topic_result in state["topic_results"]:
            topic_id = topic_result["topic_id"]
            status = topic_result["research_status"]
            topic_record = db.scalar(
                select(TopicResearchRecord).where(
                    TopicResearchRecord.curriculum_id == state["curriculum_id"],
                    TopicResearchRecord.topic_id == topic_id,
                )
            )
            if topic_record is None:
                topic_record = TopicResearchRecord(
                    curriculum_id=state["curriculum_id"],
                    topic_id=topic_id,
                    topic_title=topic_result["topic_title"],
                    research_status=status,
                    error=topic_result["error"],
                    researched_at=now,
                )
                db.add(topic_record)
            else:
                topic_record.topic_title = topic_result["topic_title"]
                topic_record.research_status = status
                topic_record.error = topic_result["error"]
                topic_record.researched_at = now

            if status != ResearchStatus.FAILED.value:
                db.execute(
                    delete(LearningResourceRecord).where(
                        LearningResourceRecord.curriculum_id == state["curriculum_id"],
                        LearningResourceRecord.topic_id == topic_id,
                    )
                )
                resources = (
                    topic_result["resources"] + topic_result["unverified_resources"]
                )
                for resource_data in resources:
                    resource_data = dict(resource_data)
                    resource_data["topic_title"] = topic_result["topic_title"]
                    resource_data["url_hash"] = resource_url_hash(resource_data["url"])
                    resource_data["researched_at"] = now
                    db.add(LearningResourceRecord(**resource_data))
        db.commit()
    except Exception as error:
        db.rollback()
        raise ResourcePersistenceError(
            "Learning resources could not be saved."
        ) from error
    return {}


def build_resource_research_graph():
    graph = StateGraph(ResourceResearchState)
    graph.add_node("load_confirmed_curriculum", load_confirmed_curriculum)
    graph.add_node("prepare_topic_queries", prepare_topic_queries)
    graph.add_node("search_resources", search_resources)
    graph.add_node("normalize_candidates", normalize_candidates)
    graph.add_node("verify_resource_urls", verify_resource_urls)
    graph.add_node("extract_page_content", extract_page_content)
    graph.add_node("evaluate_resource_quality", evaluate_resource_quality)
    graph.add_node("rank_resources", rank_resources)
    graph.add_node("save_resources", save_resources)
    graph.add_edge(START, "load_confirmed_curriculum")
    graph.add_edge("load_confirmed_curriculum", "prepare_topic_queries")
    graph.add_edge("prepare_topic_queries", "search_resources")
    graph.add_edge("search_resources", "normalize_candidates")
    graph.add_edge("normalize_candidates", "verify_resource_urls")
    graph.add_edge("verify_resource_urls", "extract_page_content")
    graph.add_edge("extract_page_content", "evaluate_resource_quality")
    graph.add_edge("evaluate_resource_quality", "rank_resources")
    graph.add_edge("rank_resources", "save_resources")
    graph.add_edge("save_resources", END)
    return graph.compile()


resource_research_graph = build_resource_research_graph()


def run_resource_research(
    curriculum_id: int,
    db: Session,
    refresh: bool = False,
) -> dict[str, Any]:
    return resource_research_graph.invoke(
        {
            "curriculum_id": curriculum_id,
            "db": db,
            "refresh": refresh,
        }
    )
