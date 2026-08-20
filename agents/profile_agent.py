"""
Candidate Profile Agent.

Uses the configured LLM to convert resume text
into a structured candidate profile.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from utils.llm_client import get_llm


class Education(BaseModel):
    """Structured education information."""

    institution: str = ""
    degree: str = ""
    cgpa: str = ""
    percentage: str = ""
    dates: str = ""


class Project(BaseModel):
    """Structured project information."""

    title: str = ""
    tech: str = ""
    description: str = ""


class Experience(BaseModel):
    """Structured internship/work experience."""

    role: str = ""
    company: str = ""
    location: str = ""
    dates: str = ""
    details: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    name: str = ""
    career_summary: str = ""

    education: list[Education] = Field(
        default_factory=list
    )

    technical_skills: list[str] = Field(
        default_factory=list
    )

    soft_skills: list[str] = Field(
        default_factory=list
    )

    projects: list[Project] = Field(
        default_factory=list
    )

    certifications: list[str] = Field(
        default_factory=list
    )

    experience: list[Experience] = Field(
        default_factory=list
    )

    achievements: list[str] = Field(
        default_factory=list
    )

    target_role_suggestions: list[str] = Field(
        default_factory=list
    )


PROFILE_PROMPT = """
You are an AI Career Profile Agent.

Analyze the resume below and create a structured candidate profile.

IMPORTANT:
- Use only information actually present in the resume.
- Do not invent experience, skills, projects, or education.
- Missing information should remain empty.
- Keep technical skills separate from soft skills.
- Keep project descriptions concise.
- For education, provide:
  - institution
  - degree
  - cgpa if available
  - percentage if available
  - dates if available
- For each project, provide:
  - title
  - tech
  - description
- For each experience entry, provide:
  - role
  - company
  - location
  - dates
  - details as a list of concise statements
- Suggest suitable target roles based only on the candidate's actual background.

Resume:
----------------
{resume_text}
----------------
"""


def create_candidate_profile(resume_text: str) -> dict:
    """Generate a structured candidate profile using the configured LLM."""

    if not resume_text.strip():
        raise ValueError("Resume text is empty.")

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        CandidateProfile
    )

    prompt = PROFILE_PROMPT.format(
        resume_text=resume_text
    )

    profile = structured_llm.invoke(prompt)

    if isinstance(profile, CandidateProfile):
        return profile.model_dump()

    if isinstance(profile, dict):
        return profile

    raise ValueError(
        f"Unexpected structured output type: "
        f"{type(profile).__name__}"
    )