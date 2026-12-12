import hashlib


def topic_resource_id(curriculum_id: int, topic_title: str) -> str:
    normalized_title = " ".join(topic_title.casefold().split())
    digest = hashlib.sha256(
        f"{curriculum_id}:{normalized_title}".encode("utf-8")
    ).hexdigest()[:20]
    return f"{curriculum_id}:{digest}"


def resource_id_for_url(topic_id: str, url: str) -> str:
    return hashlib.sha256(f"{topic_id}:{url}".encode("utf-8")).hexdigest()


def resource_url_hash(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()
