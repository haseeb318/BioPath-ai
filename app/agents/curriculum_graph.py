from typing import Any, NotRequired, TypedDict

from app.agents.curriculum import (
    build_curriculum,
    topological_sort,
    validate_dependencies,
)


class CurriculumGraphState(TypedDict, total=False):
    topics: list[Any]
    curriculum: dict[str, Any]
    ordered_topics: list[str]


def order_topics_node(state: CurriculumGraphState) -> dict[str, Any]:
    topics = state["topics"]
    curriculum = build_curriculum(topics)
    validated = validate_dependencies(curriculum, topics)
    ordered = topological_sort(validated)
    return {
        "curriculum": validated.model_dump(),
        "ordered_topics": ordered,
    }


try:
    from langgraph.graph import END, START, StateGraph

    def build_curriculum_graph():
        graph = StateGraph(CurriculumGraphState)
        graph.add_node("order_topics", order_topics_node)
        graph.add_edge(START, "order_topics")
        graph.add_edge("order_topics", END)
        return graph.compile()
except ImportError:
    build_curriculum_graph = None
