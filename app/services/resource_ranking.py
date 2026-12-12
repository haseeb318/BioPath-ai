from app.schemas.resources import (
    Difficulty,
    EvaluationStatus,
    LearningResource,
    ResearchStatus,
    ResourceType,
    SourceTrustLevel,
    TopicResources,
    VerificationStatus,
)
from app.core.config import get_settings

MAX_UNVERIFIED_RESOURCES = 3


def _ranking_score(resource: LearningResource) -> float:
    settings = get_settings()
    score = resource.relevance_score or 0
    if resource.source_trust_level == SourceTrustLevel.TRUSTED_DOMAIN_LIST:
        score += settings.resource_trusted_source_bonus
    if resource.verification_status == VerificationStatus.VERIFIED_ACCESSIBLE:
        score += settings.resource_accessible_bonus
    elif resource.verification_status == VerificationStatus.REDIRECTED:
        score += settings.resource_redirected_bonus
    score += min(12, len(resource.topic_coverage) * settings.resource_coverage_bonus)
    if resource.difficulty == Difficulty.UNKNOWN:
        score -= 2
    return score


def rank_topic_resources(
    topic_id: str,
    topic_title: str,
    resources: list[LearningResource],
    research_status: ResearchStatus,
    error: str | None = None,
) -> TopicResources:
    settings = get_settings()
    evaluated = [
        resource
        for resource in resources
        if resource.evaluation_status == EvaluationStatus.EVALUATED
        and resource.verification_status
        in {VerificationStatus.VERIFIED_ACCESSIBLE, VerificationStatus.REDIRECTED}
        and resource.suitable_for_learning is True
        and (resource.relevance_score or 0) >= settings.resource_min_relevance_score
    ]
    evaluated.sort(key=lambda resource: (-_ranking_score(resource), resource.resource_id))

    selected: list[LearningResource] = []
    selected_types: set[ResourceType] = set()
    remaining = list(evaluated)
    while remaining and len(selected) < settings.resource_max_recommendations:
        remaining.sort(
            key=lambda resource: (
                -(
                    _ranking_score(resource)
                    + (
                        settings.resource_type_diversity_bonus
                        if resource.resource_type not in selected_types
                        else 0
                    )
                ),
                resource.resource_id,
            )
        )
        chosen = remaining.pop(0)
        selected.append(chosen)
        selected_types.add(chosen.resource_type)

    selected_ids = {resource.resource_id for resource in selected}
    unverified = [
        resource
        for resource in resources
        if resource.resource_id not in selected_ids
        and (
            resource.evaluation_status != EvaluationStatus.EVALUATED
            or resource.verification_status
            not in {VerificationStatus.VERIFIED_ACCESSIBLE, VerificationStatus.REDIRECTED}
        )
    ][:MAX_UNVERIFIED_RESOURCES]
    return TopicResources(
        topic_id=topic_id,
        topic_title=topic_title,
        resources=selected,
        unverified_resources=unverified,
        research_status=research_status,
        error=error,
    )
