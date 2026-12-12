from pydantic import BaseModel, ConfigDict, Field, field_validator


class TopicDependency(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic: str = Field(min_length=1)
    prerequisites: list[str] = Field(default_factory=list)
    learning_objective: str = Field(min_length=1)

    @field_validator("topic", "learning_objective")
    @classmethod
    def require_meaningful_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text fields must not be blank.")
        return value.strip()

    @field_validator("prerequisites")
    @classmethod
    def clean_prerequisites(cls, prerequisites: list[str]) -> list[str]:
        cleaned = [item.strip() for item in prerequisites]
        if any(not item for item in cleaned):
            raise ValueError("Prerequisite names must not be blank.")
        return cleaned


class CurriculumPlan(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    ordered_topics: list[str] = Field(default_factory=list)
    dependencies: list[TopicDependency] = Field(default_factory=list)
