from enum import StrEnum
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


class VerificationStatus(StrEnum):
    VERIFIED_ACCESSIBLE = "VERIFIED_ACCESSIBLE"
    REDIRECTED = "REDIRECTED"
    BLOCKED = "BLOCKED"
    NOT_FOUND = "NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    INVALID_URL = "INVALID_URL"
    NOT_CHECKED = "NOT_CHECKED"
    SERVER_ERROR = "SERVER_ERROR"


class EvaluationStatus(StrEnum):
    EVALUATED = "EVALUATED"
    NOT_EVALUATED = "NOT_EVALUATED"
    FAILED = "FAILED"


class Difficulty(StrEnum):
    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"
    UNKNOWN = "Unknown"


class ResourceType(StrEnum):
    ARTICLE = "Article"
    VIDEO = "Video"
    TUTORIAL = "Tutorial"
    INTERACTIVE = "Interactive"
    COURSE = "Course"
    OTHER = "Other"
    UNKNOWN = "Unknown"


class ResearchStatus(StrEnum):
    NOT_RESEARCHED = "NOT_RESEARCHED"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CACHED = "CACHED"


class SourceTrustLevel(StrEnum):
    TRUSTED_DOMAIN_LIST = "TRUSTED_DOMAIN_LIST"
    OTHER_DOMAIN = "OTHER_DOMAIN"
    UNKNOWN = "UNKNOWN"


class ResourceEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevance_score: float = Field(ge=0, le=100)
    topic_coverage: list[str] = Field(default_factory=list)
    difficulty: Difficulty = Difficulty.UNKNOWN
    resource_type: ResourceType = ResourceType.UNKNOWN
    explanation: str = Field(min_length=1, max_length=500)
    suitable_for_learning: bool
    scientific_accuracy_indicators: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list, max_length=20)


class ResourceEvaluationResponse(BaseModel):
    relevance_score: float
    topic_coverage: list[str]
    difficulty: str
    resource_type: str
    explanation: str
    suitable_for_learning: bool
    scientific_accuracy_indicators: list[str]
    limitations: list[str]


class LearningResource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resource_id: str
    curriculum_id: int
    topic_id: str
    title: str = Field(min_length=1, max_length=500)
    url: str
    final_url: str | None = None
    domain: str
    description: str = ""
    resource_type: ResourceType = ResourceType.UNKNOWN
    difficulty: Difficulty = Difficulty.UNKNOWN
    relevance_score: float | None = Field(default=None, ge=0, le=100)
    topic_coverage: list[str] = Field(default_factory=list)
    scientific_accuracy_indicators: list[str] = Field(default_factory=list)
    evaluation_explanation: str | None = None
    suitable_for_learning: bool | None = None
    verification_status: VerificationStatus
    verification_note: str | None = None
    source_trust_level: SourceTrustLevel = SourceTrustLevel.UNKNOWN
    evaluation_status: EvaluationStatus = EvaluationStatus.NOT_EVALUATED
    evaluation_notes: list[str] = Field(default_factory=list)

    @field_validator("url", "final_url")
    @classmethod
    def validate_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Resource URLs must use HTTP or HTTPS and include a hostname.")
        if parsed.username or parsed.password:
            raise ValueError("Resource URLs must not contain credentials.")
        return value


class TopicResources(BaseModel):
    topic_id: str
    topic_title: str
    resources: list[LearningResource] = Field(default_factory=list)
    unverified_resources: list[LearningResource] = Field(default_factory=list)
    research_status: ResearchStatus
    error: str | None = None


class CurriculumResourcesResponse(BaseModel):
    curriculum_id: int
    chapter_title: str | None
    topics: list[TopicResources]


class TopicResourceResponse(BaseModel):
    curriculum_id: int
    chapter_title: str | None
    topic: TopicResources


class ResourceResearchResponse(CurriculumResourcesResponse):
    refreshed: bool
