from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class SavedChapterOutline(Base):
    __tablename__ = "chapter_outlines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    chapter_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    subject: Mapped[str | None] = mapped_column(String(100), nullable=True)
    outline_data: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class LearningResourceRecord(Base):
    __tablename__ = "learning_resources"
    __table_args__ = (
        UniqueConstraint(
            "curriculum_id",
            "topic_id",
            "url_hash",
            name="uq_learning_resource_curriculum_topic_url",
        ),
    )

    resource_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    curriculum_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    topic_id: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    url_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    topic_title: Mapped[str] = mapped_column(String(300), nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    final_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    domain: Mapped[str] = mapped_column(String(253), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    resource_type: Mapped[str] = mapped_column(String(30), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(30), nullable=False)
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    topic_coverage: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    scientific_accuracy_indicators: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
    )
    evaluation_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    suitable_for_learning: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    verification_status: Mapped[str] = mapped_column(String(30), nullable=False)
    verification_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_trust_level: Mapped[str] = mapped_column(String(40), nullable=False)
    evaluation_status: Mapped[str] = mapped_column(String(30), nullable=False)
    evaluation_notes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    researched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


class TopicResearchRecord(Base):
    __tablename__ = "topic_research"
    __table_args__ = (
        UniqueConstraint("curriculum_id", "topic_id", name="uq_topic_research_curriculum_topic"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    curriculum_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    topic_id: Mapped[str] = mapped_column(String(160), nullable=False)
    topic_title: Mapped[str] = mapped_column(String(300), nullable=False)
    research_status: Mapped[str] = mapped_column(String(30), nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    researched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class ResourceSearchCache(Base):
    __tablename__ = "resource_search_cache"

    query_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    results: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
