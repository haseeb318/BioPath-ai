import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str
    gemini_api_key: str | None
    gemini_model: str
    gemini_fallback_model: str
    tavily_api_key: str | None
    trusted_domains: tuple[str, ...]
    resource_cache_ttl_hours: int
    tavily_max_results: int
    resource_min_relevance_score: int
    resource_max_recommendations: int
    resource_trusted_source_bonus: int
    resource_accessible_bonus: int
    resource_redirected_bonus: int
    resource_coverage_bonus: int
    resource_type_diversity_bonus: int


def get_settings() -> Settings:
    trusted_domains = os.getenv(
        "BIOPATH_TRUSTED_DOMAINS",
        "khanacademy.org,ncbi.nlm.nih.gov,biointeractive.org,nature.com,"
        "openstax.org,scitable.com",
    )
    return Settings(
        database_url=os.getenv("DATABASE_URL", "sqlite:///./biopath.db"),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_fallback_model=os.getenv(
            "GEMINI_FALLBACK_MODEL",
            "gemini-3.6-flash",
        ),
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        trusted_domains=tuple(
            domain.strip().lower().lstrip(".")
            for domain in trusted_domains.split(",")
            if domain.strip()
        ),
        resource_cache_ttl_hours=max(
            1,
            int(os.getenv("RESOURCE_SEARCH_CACHE_TTL_HOURS", "24")),
        ),
        tavily_max_results=min(
            10,
            max(1, int(os.getenv("TAVILY_MAX_RESULTS", "5"))),
        ),
        resource_min_relevance_score=min(
            100,
            max(0, int(os.getenv("RESOURCE_MIN_RELEVANCE_SCORE", "35"))),
        ),
        resource_max_recommendations=min(
            3,
            max(1, int(os.getenv("RESOURCE_MAX_RECOMMENDATIONS", "3"))),
        ),
        resource_trusted_source_bonus=max(
            0,
            int(os.getenv("RESOURCE_TRUSTED_SOURCE_BONUS", "8")),
        ),
        resource_accessible_bonus=max(
            0,
            int(os.getenv("RESOURCE_ACCESSIBLE_BONUS", "10")),
        ),
        resource_redirected_bonus=max(
            0,
            int(os.getenv("RESOURCE_REDIRECTED_BONUS", "8")),
        ),
        resource_coverage_bonus=max(
            0,
            int(os.getenv("RESOURCE_COVERAGE_BONUS", "4")),
        ),
        resource_type_diversity_bonus=max(
            0,
            int(os.getenv("RESOURCE_TYPE_DIVERSITY_BONUS", "5")),
        ),
    )
