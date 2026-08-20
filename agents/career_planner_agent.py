"""
Career Planner Agent.

Uses the candidate profile, skill-gap analysis, and
RAG recommendations to decide the next career actions.
"""

from __future__ import annotations

from utils.llm_client import get_llm


def decide_career_actions(
    candidate_profile: dict,
    skill_gap: dict,
    target_role: str,
) -> dict:
    """
    Decide which career actions should be prioritized.

    This is the decision-making layer of the agent.
    """

    actions: list[str] = []

    readiness = skill_gap.get(
        "skill_readiness",
        0,
    )

    top_gaps = skill_gap.get(
        "top_gaps",
        [],
    )

    # --------------------------------------------
    # Learning decision
    # --------------------------------------------

    if top_gaps:
        actions.append("learning")

    # --------------------------------------------
    # Project decision
    # --------------------------------------------

    projects = candidate_profile.get(
        "projects",
        [],
    )

    if not projects:
        actions.append("project")

    elif len(projects) < 2:
        actions.append("project")

    # --------------------------------------------
    # Interview decision
    # --------------------------------------------

    if readiness < 60:
        actions.append("mock_interview")

    # --------------------------------------------
    # Deployment decision
    # --------------------------------------------

    gap_names = {
        item.get("skill", "").lower()
        for item in top_gaps
    }

    if (
        "cloud" in gap_names
        or "docker" in gap_names
        or "apis" in gap_names
    ):
        actions.append("deployment")

    return {
        "target_role": target_role,
        "readiness": readiness,
        "priority_actions": actions,
        "top_skill_gaps": top_gaps,
    }


def generate_career_plan(
    candidate_profile: dict,
    skill_gap: dict,
    rag_recommendations: str,
    target_role: str,
    decisions: dict,
) -> str:
    """
    Generate the final personalized career plan
    using the decisions made by the agent.
    """

    llm = get_llm()

    profile_summary = candidate_profile.get(
        "career_summary",
        "",
    )

    technical_skills = candidate_profile.get(
        "technical_skills",
        [],
    )

    actions = decisions.get(
        "priority_actions",
        [],
    )

    gaps = decisions.get(
        "top_skill_gaps",
        [],
    )

    gap_text = "\n".join(
        [
            (
                f"- {item['skill']}: "
                f"{item['gap']}% gap, "
                f"priority={item['priority']}"
            )
            for item in gaps
        ]
    )

    prompt = f"""
You are the Career Planner Agent in an Agentic AI system.

Candidate target role:
{target_role}

Candidate summary:
{profile_summary}

Current technical skills:
{", ".join(technical_skills)}

Skill gaps:
{gap_text}

Agent decisions:
{", ".join(actions)}

Existing RAG learning recommendations:
{rag_recommendations}

Create a practical personalized career plan.

The plan must include:

1. Current situation
2. Highest-priority skill gaps
3. What to learn first
4. Projects to build
5. Interview preparation
6. Deployment/cloud preparation if relevant
7. 30-day action plan
8. 60-day action plan
9. 90-day action plan
10. Final recommendation

Rules:
- Base recommendations on the candidate information.
- Prioritize large skill gaps.
- Do not invent candidate experience.
- Be realistic for a fresher / entry-level candidate.
- Clearly explain why each action is recommended.
"""

    response = llm.invoke(prompt)

    return (
        response.content
        if hasattr(response, "content")
        else str(response)
    )