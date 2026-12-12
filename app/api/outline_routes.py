from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.models import SavedChapterOutline
from app.schemas.outline import ChapterOutline
from app.services.image_processing import (
    MAX_UPLOAD_BYTES,
    ImageUploadError,
    process_uploaded_image,
)
from app.services.outline_extraction import OutlineExtractionError, extract_outline
from app.agents.curriculum_graph import order_topics_node
from app.schemas.curriculum import CurriculumPlan
from app.agents.curriculum import CurriculumValidationError

router = APIRouter(prefix="/api/v1/outline", tags=["chapter outline"])


class SavedOutlineResponse(BaseModel):
    id: int
    chapter_title: str | None
    subject: str | None
    outline: ChapterOutline
    confirmed: bool
    created_at: datetime
    curriculum: CurriculumPlan | None = None
    ordered_topics: list[str] = []

    model_config = ConfigDict(from_attributes=True)


@router.post("/extract", response_model=ChapterOutline)
async def extract_chapter_outline(
    file: Annotated[UploadFile | None, File(description="JPG, PNG, or WEBP chapter outline image")] = None,
) -> ChapterOutline:
    if file is None:
        raise HTTPException(status_code=400, detail="Upload a chapter-outline image.")

    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        prepared_image = process_uploaded_image(contents, file.filename, file.content_type)
        return extract_outline(prepared_image)
    except ImageUploadError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except OutlineExtractionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    finally:
        await file.close()


@router.post("/confirm", response_model=SavedOutlineResponse, status_code=201)
def confirm_chapter_outline(
    outline: ChapterOutline,
    db: Annotated[Session, Depends(get_db)],
) -> SavedOutlineResponse:
    if not outline.topics:
        raise HTTPException(status_code=422, detail="Add at least one topic before saving the outline.")

    record = SavedChapterOutline(
        chapter_title=outline.chapter_title,
        subject=outline.subject,
        outline_data=outline.model_dump(mode="json"),
        confirmed=True,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="The outline could not be saved. Please try again.",
        ) from error
    return SavedOutlineResponse(
        id=record.id,
        chapter_title=record.chapter_title,
        subject=record.subject,
        outline=outline,
        confirmed=record.confirmed,
        created_at=record.created_at,
    )


@router.post("/curriculum/{outline_id}", response_model=SavedOutlineResponse)
def create_confirmed_outline_curriculum(
    outline_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> SavedOutlineResponse:
    record = db.scalar(
        select(SavedChapterOutline).where(
            SavedChapterOutline.id == outline_id,
            SavedChapterOutline.confirmed.is_(True),
        )
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Confirmed outline not found.")

    outline = ChapterOutline.model_validate(record.outline_data)
    try:
        result = order_topics_node({"topics": outline.topics})
    except CurriculumValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    stored_data = dict(record.outline_data)
    stored_data["curriculum"] = result["curriculum"]
    stored_data["ordered_topics"] = result["ordered_topics"]
    record.outline_data = stored_data
    try:
        db.commit()
        db.refresh(record)
    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="The curriculum could not be saved. Please try again.",
        ) from error

    return SavedOutlineResponse(
        id=record.id,
        chapter_title=record.chapter_title,
        subject=record.subject,
        outline=outline,
        confirmed=record.confirmed,
        created_at=record.created_at,
        curriculum=CurriculumPlan.model_validate(result["curriculum"]),
        ordered_topics=result["ordered_topics"],
    )


@router.get("/{outline_id}", response_model=SavedOutlineResponse)
def get_confirmed_outline(
    outline_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> SavedOutlineResponse:
    record = db.scalar(
        select(SavedChapterOutline).where(
            SavedChapterOutline.id == outline_id,
            SavedChapterOutline.confirmed.is_(True),
        )
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Confirmed outline not found.")
    curriculum_data = record.outline_data.get("curriculum")
    ordered_topics = record.outline_data.get("ordered_topics", [])
    return SavedOutlineResponse(
        id=record.id,
        chapter_title=record.chapter_title,
        subject=record.subject,
        outline=ChapterOutline.model_validate(record.outline_data),
        confirmed=record.confirmed,
        created_at=record.created_at,
        curriculum=(
            CurriculumPlan.model_validate(curriculum_data)
            if curriculum_data
            else None
        ),
        ordered_topics=ordered_topics,
    )
