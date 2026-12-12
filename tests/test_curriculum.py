import pytest

from app.agents.curriculum import (
    CircularDependencyError,
    CurriculumValidationError,
    detect_circular_dependencies,
    topological_sort,
    validate_dependencies,
)
from app.agents.curriculum_graph import order_topics_node
from app.schemas.curriculum import CurriculumPlan, TopicDependency


def make_plan(dependencies: dict[str, list[str]]) -> CurriculumPlan:
    return CurriculumPlan(
        ordered_topics=list(dependencies),
        dependencies=[
            TopicDependency(
                topic=topic,
                prerequisites=prerequisites,
                learning_objective=f"Understand {topic}.",
            )
            for topic, prerequisites in dependencies.items()
        ],
    )


def test_valid_dependencies_are_sorted_deterministically() -> None:
    dependencies = {
        "DNA Replication": ["DNA Structure"],
        "DNA Structure": [],
        "Transcription": ["DNA Structure"],
        "Genetic Code": [],
        "Translation": ["Transcription", "Genetic Code"],
    }
    plan = validate_dependencies(make_plan(dependencies), list(dependencies))
    ordered = topological_sort(plan)

    assert ordered.count("DNA Structure") == 1
    assert len(ordered) == len(dependencies)
    assert ordered.index("DNA Structure") < ordered.index("DNA Replication")
    assert ordered.index("DNA Structure") < ordered.index("Transcription")
    assert ordered.index("Transcription") < ordered.index("Translation")
    assert ordered.index("Genetic Code") < ordered.index("Translation")


def test_unknown_prerequisite_is_rejected() -> None:
    plan = make_plan({
        "DNA Structure": [],
        "DNA Replication": ["Chromosomes"],
    })
    with pytest.raises(CurriculumValidationError, match="Unknown prerequisite"):
        validate_dependencies(plan, ["DNA Structure", "DNA Replication"])


def test_missing_topic_is_rejected() -> None:
    plan = make_plan({"DNA Structure": []})
    with pytest.raises(CurriculumValidationError, match="Missing dependency"):
        validate_dependencies(plan, ["DNA Structure", "DNA Replication"])


def test_self_dependency_is_rejected() -> None:
    plan = make_plan({"DNA Structure": ["dna structure"]})
    with pytest.raises(CurriculumValidationError, match="itself"):
        validate_dependencies(plan, ["DNA Structure"])


def test_circular_dependency_is_detected() -> None:
    dependencies = {
        "Topic A": ["Topic B"],
        "Topic B": ["Topic A"],
    }
    with pytest.raises(CircularDependencyError, match="Circular dependency"):
        detect_circular_dependencies(dependencies)


def test_independent_topics_are_allowed_and_sorted() -> None:
    dependencies = {
        "DNA Structure": [],
        "Genetic Code": [],
        "DNA Replication": ["DNA Structure"],
    }
    ordered = topological_sort(dependencies)
    assert set(ordered) == set(dependencies)
    assert ordered.index("DNA Structure") < ordered.index("DNA Replication")


def test_circular_dependency_topological_sort_raises() -> None:
    dependencies = {
        "Topic A": ["Topic B"],
        "Topic B": ["Topic A"],
    }
    with pytest.raises(CircularDependencyError, match="Circular dependency"):
        topological_sort(dependencies)


def test_order_topics_node_integrates_validation_and_sort(monkeypatch) -> None:
    import app.agents.curriculum_graph as graph

    def fake_build(topics):
        return make_plan({
            "DNA Structure": [],
            "DNA Replication": ["DNA Structure"],
        })

    monkeypatch.setattr(graph, "build_curriculum", fake_build)
    result = graph.order_topics_node({
        "topics": ["DNA Structure", "DNA Replication"],
    })

    assert result["ordered_topics"].index("DNA Structure") < result["ordered_topics"].index("DNA Replication")
    assert result["curriculum"]["dependencies"][0]["topic"] == "DNA Structure"
