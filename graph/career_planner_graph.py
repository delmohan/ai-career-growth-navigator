"""
LangGraph workflow for the Agentic AI Career Planner.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.career_planner_agent import (
    decide_career_actions,
    generate_career_plan,
)


class CareerPlannerState(TypedDict, total=False):
    candidate_profile: dict[str, Any]
    skill_gap: dict[str, Any]
    rag_recommendations: str
    target_role: str

    decisions: dict[str, Any]
    career_plan: str


def analyze_candidate(
    state: CareerPlannerState,
) -> CareerPlannerState:
    """Analyze the candidate and decide priority actions."""

    decisions = decide_career_actions(
        candidate_profile=state["candidate_profile"],
        skill_gap=state["skill_gap"],
        target_role=state["target_role"],
    )

    return {
        "decisions": decisions,
    }


def generate_plan(
    state: CareerPlannerState,
) -> CareerPlannerState:
    """Generate the personalized career plan."""

    plan = generate_career_plan(
        candidate_profile=state["candidate_profile"],
        skill_gap=state["skill_gap"],
        rag_recommendations=state.get(
            "rag_recommendations",
            "",
        ),
        target_role=state["target_role"],
        decisions=state["decisions"],
    )

    return {
        "career_plan": plan,
    }


def build_career_planner_graph():
    """Build the LangGraph agent workflow."""

    workflow = StateGraph(
        CareerPlannerState
    )

    workflow.add_node(
        "analyze_candidate",
        analyze_candidate,
    )

    workflow.add_node(
        "generate_plan",
        generate_plan,
    )

    workflow.add_edge(
        START,
        "analyze_candidate",
    )

    workflow.add_edge(
        "analyze_candidate",
        "generate_plan",
    )

    workflow.add_edge(
        "generate_plan",
        END,
    )

    return workflow.compile()


career_planner_graph = build_career_planner_graph()