"""
RAG generation layer for AI Career Growth Navigator.
"""

from __future__ import annotations

from utils.llm_client import get_llm


def generate_learning_recommendations(
    target_role: str,
    skill_gaps: list[dict],
    resources: list[dict],
) -> str:
    """Generate personalized learning recommendations from retrieved resources."""

    if not skill_gaps:
        return "No major skill gaps were found."

    gap_text = "\n".join(
        [
            f"- {item['skill']}: "
            f"gap={item['gap']}%, "
            f"priority={item['priority']}"
            for item in skill_gaps
        ]
    )

    resource_text = "\n".join(
        [
            (
                f"- {resource['title']} | "
                f"Skill: {resource['skill']} | "
                f"Level: {resource['level']} | "
                f"Topics: {', '.join(resource.get('topics', []))} | "
                f"Project: {resource.get('project', '')} | "
                f"Estimated hours: {resource.get('estimated_hours', 'N/A')}"
            )
            for resource in resources
        ]
    )

    prompt = f"""
You are an AI Career Learning Advisor.

Target role:
{target_role}

Candidate skill gaps:
{gap_text}

Retrieved learning resources:
{resource_text}

Create a personalized learning plan.

Your response must contain:

1. Top 3 priorities
2. Recommended learning sequence
3. Recommended resources from the retrieved context
4. A practical project for each major skill gap
5. Estimated learning time
6. A 30-day learning roadmap
7. A short explanation of why each recommendation matches the candidate's skill gap

Important:
- Use the retrieved resources as the primary source.
- Do not invent course names or resources that are not present in the context.
- Make the recommendations practical for an entry-level candidate.
- Keep the response structured and easy to understand.
"""

    llm = get_llm()

    response = llm.invoke(prompt)

    return (
        response.content
        if hasattr(response, "content")
        else str(response)
    )