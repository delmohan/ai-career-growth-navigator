"""
RAG retrieval layer for Career Growth Navigator.
"""

from __future__ import annotations

from rag.vector_store import get_vector_store


def retrieve_learning_resources(
    skill_gaps: list[str],
    target_role: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve learning resources relevant to the candidate's
    skill gaps and target role.
    """

    if not skill_gaps:
        return []

    query = (
        f"Target role: {target_role}. "
        f"Important skill gaps: "
        f"{', '.join(skill_gaps)}. "
        f"Recommend learning resources, courses, "
        f"projects, and practical topics for these gaps."
    )

    store = get_vector_store()

    return store.search(
        query,
        top_k=top_k,
    )