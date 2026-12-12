from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.resource_research import (
    CurriculumNotFoundError,
    CurriculumNotReadyError,
    ResourcePersistenceError,
    load_confirmed_curriculum,
    run_resource_research,
)
from app.database.connection import get_db
from app.database.models import LearningResourceRecord, TopicResearchRecord
from app.schemas.resources import (
    CurriculumResourcesResponse,
    LearningResource,
    ResearchStatus,
    ResourceResearchResponse,
    TopicResourceResponse,
    TopicResources,
)
from app.services.resource_ranking import rank_topic_resources

router = APIRouter(prefix="/api/v1/resources", tags=["learning resources"])


def _topic_resource_groups(
    curriculum_id: int,
    db: Session,
) -> tuple[str | None, list[TopicResources]]:
    try:
        curriculum_data = load_confirmed_curriculum(
            {"curriculum_id": curriculum_id, "db": db}
        )
    except CurriculumNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except CurriculumNotReadyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    topic_ids = {topic["topic_id"]: topic for topic in curriculum_data["curriculum_topics"]}
    topic_states = {
        row.topic_id: row
        for row in db.scalars(
            select(TopicResearchRecord).where(
                TopicResearchRecord.curriculum_id == curriculum_id
            )
        )
    }
    resources_by_topic: dict[str, list[LearningResource]] = {
        topic_id: [] for topic_id in topic_ids
    }
    for row in db.scalars(
        select(LearningResourceRecord)
        .where(LearningResourceRecord.curriculum_id == curriculum_id)
        .order_by(LearningResourceRecord.researched_at.desc())
    ):
        if row.topic_id not in resources_by_topic:
            continue
        resources_by_topic[row.topic_id].append(
            LearningResource(
                resource_id=row.resource_id,
                curriculum_id=row.curriculum_id,
                topic_id=row.topic_id,
                title=row.title,
                url=row.url,
                final_url=row.final_url,
                domain=row.domain,
                description=row.description,
                resource_type=row.resource_type,
                difficulty=row.difficulty,
                relevance_score=row.relevance_score,
                topic_coverage=row.topic_coverage,
                scientific_accuracy_indicators=row.scientific_accuracy_indicators,
                evaluation_explanation=row.evaluation_explanation,
                suitable_for_learning=row.suitable_for_learning,
                verification_status=row.verification_status,
                verification_note=row.verification_note,
                source_trust_level=row.source_trust_level,
                evaluation_status=row.evaluation_status,
                evaluation_notes=row.evaluation_notes,
            )
        )

    groups: list[TopicResources] = []
    for topic_id, topic in topic_ids.items():
        research = topic_states.get(topic_id)
        status = (
            ResearchStatus(research.research_status)
            if research
            else ResearchStatus.NOT_RESEARCHED
        )
        groups.append(
            rank_topic_resources(
                topic_id,
                topic["title"],
                resources_by_topic[topic_id],
                status,
                research.error if research else None,
            )
        )
    return curriculum_data["chapter_title"], groups


@router.post(
    "/research/{curriculum_id}",
    response_model=ResourceResearchResponse,
)
def research_curriculum_resources(
    curriculum_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> ResourceResearchResponse:
    return _run_research(curriculum_id, db, refresh=False)


@router.post(
    "/refresh/{curriculum_id}",
    response_model=ResourceResearchResponse,
)
def refresh_curriculum_resources(
    curriculum_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> ResourceResearchResponse:
    return _run_research(curriculum_id, db, refresh=True)


def _run_research(
    curriculum_id: int,
    db: Session,
    refresh: bool,
) -> ResourceResearchResponse:
    try:
        result = run_resource_research(curriculum_id, db, refresh=refresh)
    except CurriculumNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except CurriculumNotReadyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ResourcePersistenceError as error:
        raise HTTPException(
            status_code=500,
            detail="Learning resources could not be saved.",
        ) from error

    topics = [
        TopicResources.model_validate(topic_result)
        for topic_result in result["topic_results"]
    ]
    if topics and all(topic.research_status == ResearchStatus.FAILED for topic in topics):
        detail = topics[0].error or "Resource research failed."
        status_code = 503 if "TAVILY_API_KEY is required" in detail else 502
        raise HTTPException(status_code=status_code, detail=detail)

    chapter_title = result.get("chapter_title")
    if chapter_title is None:
        chapter_title, _ = _topic_resource_groups(curriculum_id, db)
    return ResourceResearchResponse(
        curriculum_id=curriculum_id,
        chapter_title=chapter_title,
        topics=topics,
        refreshed=refresh,
    )


@router.get(
    "/curriculum/{curriculum_id}",
    response_model=CurriculumResourcesResponse,
)
def get_curriculum_resources(
    curriculum_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> CurriculumResourcesResponse:
    chapter_title, topics = _topic_resource_groups(curriculum_id, db)
    return CurriculumResourcesResponse(
        curriculum_id=curriculum_id,
        chapter_title=chapter_title,
        topics=topics,
    )


@router.get("/topic/{topic_id}", response_model=TopicResourceResponse)
def get_topic_resources(
    topic_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> TopicResourceResponse:
    if ":" not in topic_id:
        raise HTTPException(status_code=404, detail="Curriculum topic was not found.")
    curriculum_id_text, _ = topic_id.split(":", 1)
    try:
        curriculum_id = int(curriculum_id_text)
    except ValueError as error:
        raise HTTPException(status_code=404, detail="Curriculum topic was not found.") from error

    chapter_title, topics = _topic_resource_groups(curriculum_id, db)
    topic = next((item for item in topics if item.topic_id == topic_id), None)
    if topic is None:
        raise HTTPException(status_code=404, detail="Curriculum topic was not found.")
    return TopicResourceResponse(
        curriculum_id=curriculum_id,
        chapter_title=chapter_title,
        topic=topic,
    )
