"""
Skill Gap Agent for AI Career Growth Navigator.
"""

from __future__ import annotations

import json
from pathlib import Path


ROLE_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "job_roles.json"
)


def load_role_requirements(target_role: str) -> dict:
    """Load required skills for the selected target role."""

    if not ROLE_FILE.exists():
        raise FileNotFoundError(
            f"Role data file not found: {ROLE_FILE}"
        )

    with ROLE_FILE.open("r", encoding="utf-8") as file:
        roles = json.load(file)

    if target_role not in roles:
        raise ValueError(
            f"Target role '{target_role}' is not available."
        )

    return roles[target_role]["skills"]


def normalize_skill(skill: str) -> str:
    """Normalize a skill name for comparison."""

    return (
        skill.strip()
        .lower()
        .replace("-", " ")
        .replace("_", " ")
    )


def calculate_current_skill_levels(
    technical_skills: list[str],
) -> dict[str, int]:
    """
    Convert extracted resume skills into demo proficiency values.

    This is a simple MVP heuristic, not a real hiring assessment.
    """

    current = {}

    advanced_skills = {
        "agentic ai",
        "rag",
        "llm",
        "vector databases",
        "docker",
        "cloud",
    }

    for skill in technical_skills:
        normalized = normalize_skill(skill)

        if not normalized:
            continue

        if normalized in advanced_skills:
            current[normalized] = 60
        else:
            current[normalized] = 70

    return current


def perform_skill_gap_analysis(
    candidate_profile: dict,
    target_role: str,
) -> dict:
    """Compare candidate skills with target-role requirements."""

    required_skills = load_role_requirements(target_role)

    resume_skills = candidate_profile.get(
        "technical_skills",
        [],
    )

    current_skills_raw = calculate_current_skill_levels(
        resume_skills
    )

    current_lookup = {
        normalize_skill(skill): score
        for skill, score in current_skills_raw.items()
    }

    results = []

    for required_skill, required_level in required_skills.items():

        normalized_required = normalize_skill(required_skill)

        current_level = current_lookup.get(
            normalized_required,
            0,
        )

        gap = max(
            required_level - current_level,
            0,
        )

        if current_level >= required_level:
            priority = "Low"
            status = "Strong"

        elif gap <= 15:
            priority = "Medium"
            status = "Needs Improvement"

        elif gap <= 35:
            priority = "High"
            status = "Needs Improvement"

        else:
            priority = "Critical"
            status = "Major Gap"

        results.append(
            {
                "skill": required_skill,
                "current_level": current_level,
                "required_level": required_level,
                "gap": gap,
                "priority": priority,
                "status": status,
            }
        )

    results.sort(
        key=lambda item: (
            item["gap"],
            item["required_level"],
        ),
        reverse=True,
    )

    if results:
        average_required = (
            sum(
                item["required_level"]
                for item in results
            )
            / len(results)
        )

        average_current = (
            sum(
                item["current_level"]
                for item in results
            )
            / len(results)
        )
    else:
        average_required = 0
        average_current = 0

    readiness = (
        round(
            min(
                max(
                    (average_current / average_required)
                    * 100,
                    0,
                ),
                100,
            ),
            1,
        )
        if average_required
        else 0
    )

    return {
        "target_role": target_role,
        "skills": results,
        "average_current_level": round(
            average_current,
            1,
        ),
        "average_required_level": round(
            average_required,
            1,
        ),
        "skill_readiness": readiness,
        "top_gaps": results[:5],
    }