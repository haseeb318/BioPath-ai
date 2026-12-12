import heapq
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.schemas.curriculum import CurriculumPlan, TopicDependency
from app.services.llm import get_gemini_chat_model


CURRICULUM_SYSTEM_PROMPT = """You are BioPath AI's curriculum dependency planner.

Use only the supplied topic names. Do not invent, rename, merge, or omit topics.
Identify meaningful prerequisite relationships and a concise learning objective for every topic.
Use an empty prerequisite list for foundational topics.
Do not create a topic's dependency on itself or unnecessary dependencies for independent topics.
The ordered_topics field is informational only; Python will calculate the final order.
"""


class CurriculumValidationError(ValueError):
    pass


class CircularDependencyError(CurriculumValidationError):
    pass


def _topic_names(topics: Sequence[Any]) -> list[str]:
    names: list[str] = []
    for topic in topics:
        if isinstance(topic, str):
            name = topic
        elif hasattr(topic, "title"):
            name = topic.title
        elif isinstance(topic, Mapping):
            name = topic.get("title")
        else:
            name = topic
        if not isinstance(name, str) or not name.strip():
            raise CurriculumValidationError("Extracted topics must have non-empty names.")
        names.append(name.strip())

    if len({name.casefold() for name in names}) != len(names):
        raise CurriculumValidationError("The extracted topic list contains duplicate topics.")
    return names


def _normalize(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def build_curriculum(topics: Sequence[Any]) -> CurriculumPlan:
    names = _topic_names(topics)
    if not names:
        raise CurriculumValidationError("At least one extracted topic is required.")

    model = get_gemini_chat_model().with_structured_output(CurriculumPlan)
    messages = [
        SystemMessage(content=CURRICULUM_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Create prerequisite relationships and learning objectives for exactly "
                f"these topics: {names!r}"
            )
        ),
    ]
    output = model.invoke(messages)
    if isinstance(output, CurriculumPlan):
        return output
    if isinstance(output, Mapping):
        return CurriculumPlan.model_validate(output)
    if isinstance(output, str):
        return CurriculumPlan.model_validate_json(output)
    raise CurriculumValidationError("Gemini returned an invalid curriculum structure.")


def validate_dependencies(
    curriculum: CurriculumPlan | Mapping[str, Any] | Mapping[str, list[str]],
    topics: Sequence[Any],
) -> CurriculumPlan:
    extracted_names = _topic_names(topics)
    extracted_lookup = {_normalize(name): name for name in extracted_names}

    if isinstance(curriculum, CurriculumPlan):
        plan = curriculum
    elif isinstance(curriculum, Mapping):
        # Accept a dependency dictionary in tests as a convenience.
        if "dependencies" not in curriculum and "ordered_topics" not in curriculum:
            plan = CurriculumPlan(
                ordered_topics=list(extracted_names),
                dependencies=[
                    TopicDependency(
                        topic=topic,
                        prerequisites=prerequisites,
                        learning_objective=f"Understand {topic}.",
                    )
                    for topic, prerequisites in curriculum.items()
                ],
            )
        else:
            plan = CurriculumPlan.model_validate(curriculum)
    else:
        raise CurriculumValidationError("Curriculum must be a CurriculumPlan or mapping.")

    dependency_lookup: dict[str, TopicDependency] = {}
    for entry in plan.dependencies:
        canonical_topic = extracted_lookup.get(_normalize(entry.topic))
        if canonical_topic is None:
            raise CurriculumValidationError(
                f"Unknown topic in dependencies: {entry.topic!r}. "
                "Only extracted topics are allowed."
            )
        normalized_topic = _normalize(canonical_topic)
        if normalized_topic in dependency_lookup:
            raise CurriculumValidationError(
                f"Duplicate dependency entry for topic: {canonical_topic!r}."
            )

        cleaned_prerequisites: list[str] = []
        seen_prerequisites: set[str] = set()
        for prerequisite in entry.prerequisites:
            canonical_prerequisite = extracted_lookup.get(_normalize(prerequisite))
            if canonical_prerequisite is None:
                raise CurriculumValidationError(
                    f"Unknown prerequisite {prerequisite!r} for topic {canonical_topic!r}. "
                    "Prerequisites must be extracted topics."
                )
            if _normalize(canonical_prerequisite) == normalized_topic:
                raise CurriculumValidationError(
                    f"Topic {canonical_topic!r} cannot depend on itself."
                )
            if _normalize(canonical_prerequisite) not in seen_prerequisites:
                seen_prerequisites.add(_normalize(canonical_prerequisite))
                cleaned_prerequisites.append(canonical_prerequisite)

        dependency_lookup[normalized_topic] = TopicDependency(
            topic=canonical_topic,
            prerequisites=cleaned_prerequisites,
            learning_objective=entry.learning_objective.strip(),
        )

    missing = [
        name for name in extracted_names
        if _normalize(name) not in dependency_lookup
    ]
    if missing:
        raise CurriculumValidationError(
            "Missing dependency entries for extracted topics: " + ", ".join(missing)
        )

    dependencies = [
        dependency_lookup[_normalize(name)]
        for name in extracted_names
    ]
    return CurriculumPlan(
        ordered_topics=[entry.topic for entry in dependencies],
        dependencies=dependencies,
    )


def _dependency_map(dependencies: Any) -> dict[str, list[str]]:
    if isinstance(dependencies, CurriculumPlan):
        entries = dependencies.dependencies
        return {
            entry.topic: list(entry.prerequisites)
            for entry in entries
        }
    if isinstance(dependencies, Mapping):
        result: dict[str, list[str]] = {}
        for topic, prerequisites in dependencies.items():
            if isinstance(prerequisites, Sequence) and not isinstance(prerequisites, (str, bytes)):
                result[str(topic)] = [str(item) for item in prerequisites]
            elif hasattr(prerequisites, "prerequisites"):
                result[str(topic)] = list(prerequisites.prerequisites)
            else:
                result[str(topic)] = []
        return result
    if isinstance(dependencies, Sequence) and not isinstance(dependencies, (str, bytes)):
        result = {}
        for entry in dependencies:
            if hasattr(entry, "topic"):
                result[entry.topic] = list(entry.prerequisites)
            elif isinstance(entry, Mapping):
                result[str(entry["topic"])] = list(entry.get("prerequisites", []))
        return result
    raise CurriculumValidationError("Dependencies must be a mapping or dependency list.")


def detect_circular_dependencies(dependencies: Any) -> None:
    graph = _dependency_map(dependencies)
    state = {topic: 0 for topic in graph}

    def visit(topic: str, path: list[str]) -> None:
        status = state.get(topic)
        if status == 1:
            start = path.index(topic) if topic in path else 0
            cycle = path[start:] + [topic]
            raise CircularDependencyError(
                "Circular dependency detected: " + " -> ".join(cycle)
            )
        if status == 2:
            return

        state[topic] = 1
        path.append(topic)
        for prerequisite in graph.get(topic, []):
            if prerequisite not in graph:
                raise CurriculumValidationError(
                    f"Unknown prerequisite {prerequisite!r} for topic {topic!r}."
                )
            visit(prerequisite, path)
        path.pop()
        state[topic] = 2

    for topic in graph:
        if state[topic] == 0:
            visit(topic, [])


def topological_sort(dependencies: Any) -> list[str]:
    graph = _dependency_map(dependencies)
    if not graph:
        return []

    position = {topic: index for index, topic in enumerate(graph)}
    normalized_lookup = {_normalize(topic): topic for topic in graph}
    for topic, prerequisites in graph.items():
        for prerequisite in prerequisites:
            canonical = normalized_lookup.get(_normalize(prerequisite))
            if canonical is None:
                raise CurriculumValidationError(
                    f"Unknown prerequisite {prerequisite!r} for topic {topic!r}."
                )

    canonical_graph = {
        normalized_lookup[_normalize(topic)]: []
        for topic in graph
    }
    indegree = {topic: 0 for topic in canonical_graph}
    dependents = {topic: [] for topic in canonical_graph}

    for topic, prerequisites in graph.items():
        canonical_topic = normalized_lookup[_normalize(topic)]
        for prerequisite in prerequisites:
            canonical_prerequisite = normalized_lookup[_normalize(prerequisite)]
            if canonical_prerequisite == canonical_topic:
                raise CurriculumValidationError(
                    f"Topic {canonical_topic!r} cannot depend on itself."
                )
            canonical_graph[canonical_topic].append(canonical_prerequisite)
            indegree[canonical_topic] += 1
            dependents[canonical_prerequisite].append(canonical_topic)

    ready = [
        (position[topic], topic)
        for topic in canonical_graph
        if indegree[topic] == 0
    ]
    heapq.heapify(ready)
    ordered: list[str] = []

    while ready:
        _, topic = heapq.heappop(ready)
        ordered.append(topic)
        for dependent in dependents[topic]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, (position[dependent], dependent))

    if len(ordered) != len(canonical_graph):
        remaining = [topic for topic in canonical_graph if topic not in ordered]
        raise CircularDependencyError(
            "Circular dependency detected among topics: " + ", ".join(remaining)
        )
    return ordered
