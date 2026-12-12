import hashlib
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.core.config import get_settings

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class ResourceSearchError(Exception):
    pass


class TavilyConfigurationError(ResourceSearchError):
    pass


class TavilyRateLimitError(ResourceSearchError):
    pass


class TavilyUnavailableError(ResourceSearchError):
    pass


@dataclass(frozen=True)
class SearchCandidate:
    title: str
    url: str
    snippet: str
    source_domain: str
    published_date: str | None = None


def build_topic_query(
    title: str,
    subtopics: list[str],
    prerequisites: list[str] | None = None,
) -> str:
    terms = [title.strip(), *(item.strip() for item in subtopics if item.strip())]
    query = " ".join(dict.fromkeys(terms))
    query += " biology educational explanation tutorial university scientific resource"
    if prerequisites:
        query += " prerequisite context " + " ".join(
            item.strip() for item in prerequisites if item.strip()
        )
    return re.sub(r"\s+", " ", query).strip()[:400]


def normalize_query(query: str) -> str:
    return " ".join(query.casefold().split())


def query_cache_key(query: str) -> str:
    return hashlib.sha256(normalize_query(query).encode("utf-8")).hexdigest()


def _domain_for_url(url: str) -> str:
    hostname = urlsplit(url).hostname
    return (hostname or "").lower().removeprefix("www.")


def parse_tavily_results(payload: Any) -> list[SearchCandidate]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ResourceSearchError("Tavily returned an invalid search response.")

    candidates: list[SearchCandidate] = []
    seen_urls: set[str] = set()
    for result in payload["results"]:
        if not isinstance(result, dict):
            continue
        url = result.get("url")
        title = result.get("title")
        if not isinstance(url, str) or not isinstance(title, str):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        candidates.append(
            SearchCandidate(
                title=title.strip() or url,
                url=url,
                snippet=str(result.get("content") or "")[:1_000],
                source_domain=_domain_for_url(url),
                published_date=(
                    str(result["published_date"])
                    if result.get("published_date") is not None
                    else None
                ),
            )
        )
    return candidates


def search_tavily(query: str) -> list[SearchCandidate]:
    settings = get_settings()
    if not settings.tavily_api_key:
        raise TavilyConfigurationError(
            "TAVILY_API_KEY is required to research learning resources."
        )

    payload = {
        "api_key": settings.tavily_api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": settings.tavily_max_results,
        "include_answer": False,
        "include_raw_content": False,
    }
    if settings.trusted_domains:
        payload["include_domains"] = list(settings.trusted_domains)
        payload["include_domains_mode"] = "prefer"

    try:
        response = httpx.post(
            TAVILY_SEARCH_URL,
            json=payload,
            timeout=httpx.Timeout(15.0, connect=5.0),
        )
    except httpx.TimeoutException as error:
        raise TavilyUnavailableError("Tavily search timed out.") from error
    except httpx.RequestError as error:
        raise TavilyUnavailableError("Tavily search is temporarily unavailable.") from error

    if response.status_code == 429:
        raise TavilyRateLimitError("Tavily's request limit was reached.")
    if response.status_code in {401, 403}:
        raise TavilyConfigurationError(
            "Tavily rejected the API key. Check that TAVILY_API_KEY is valid."
        )
    if response.status_code >= 500:
        raise TavilyUnavailableError("Tavily search is temporarily unavailable.")
    if response.is_error:
        raise ResourceSearchError("Tavily rejected the search request.")

    try:
        return parse_tavily_results(response.json())
    except (ValueError, ResourceSearchError) as error:
        raise ResourceSearchError("Tavily returned an invalid search response.") from error


def is_trusted_domain(domain: str, trusted_domains: tuple[str, ...] | None = None) -> bool:
    domains = get_settings().trusted_domains if trusted_domains is None else trusted_domains
    normalized_domain = domain.lower().rstrip(".")
    return normalized_domain.endswith(".edu") or any(
        normalized_domain == trusted or normalized_domain.endswith("." + trusted)
        for trusted in domains
    )
