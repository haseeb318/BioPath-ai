from pydantic import BaseModel, ConfigDict, Field, field_validator


class Topic(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    subtopics: list[str] = Field(default_factory=list, max_length=50)
    section_number: str | None = Field(default=None, max_length=50)
    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Informal visual clarity estimate, not a calibrated probability.",
    )
    needs_review: bool = False

    @field_validator("subtopics")
    @classmethod
    def validate_subtopics(cls, subtopics: list[str]) -> list[str]:
        cleaned = [item.strip() for item in subtopics]
        if any(not item or len(item) > 300 for item in cleaned):
            raise ValueError("Subtopics must contain 1 to 300 characters.")
        return cleaned


class OutlineExtractionTopic(BaseModel):
    title: str
    subtopics: list[str]
    section_number: str
    needs_review: bool


class OutlineExtractionResponse(BaseModel):
    chapter_title: str
    subject: str
    topics: list[OutlineExtractionTopic]
    unreadable_text: list[str]
    extraction_notes: list[str]


class ChapterOutline(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    chapter_title: str | None = Field(default=None, max_length=300)
    subject: str | None = Field(default=None, max_length=100)
    topics: list[Topic] = Field(default_factory=list, max_length=100)
    unreadable_text: list[str] = Field(default_factory=list, max_length=100)
    extraction_notes: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("chapter_title", "subject", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("unreadable_text", "extraction_notes")
    @classmethod
    def validate_text_lists(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values]
        if any(not item or len(item) > 500 for item in cleaned):
            raise ValueError("Text entries must contain 1 to 500 characters.")
        return cleaned
