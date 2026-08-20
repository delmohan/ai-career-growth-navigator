"""
Job readiness prediction for AI Career Growth Navigator.
"""

from __future__ import annotations

from pathlib import Path

import joblib


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "model"
    / "job_readiness_model.joblib"
)


def _clamp(value: float) -> int:
    return int(
        max(
            0,
            min(
                100,
                round(value),
            ),
        )
    )


def predict_job_readiness(
    *,
    python: float,
    machine_learning: float,
    deep_learning: float,
    llm: float,
    rag: float,
    agentic_ai: float,
    cloud: float,
    docker: float,
    projects_count: int,
    certifications_count: int,
    experience_months: int,
) -> int:
    """Predict the candidate's job readiness score."""

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]

    row = {
        "python": python,
        "machine_learning": machine_learning,
        "deep_learning": deep_learning,
        "llm": llm,
        "rag": rag,
        "agentic_ai": agentic_ai,
        "cloud": cloud,
        "docker": docker,
        "projects_count": projects_count,
        "certifications_count": certifications_count,
        "experience_months": experience_months,
    }

    values = [
        row[feature]
        for feature in features
    ]

    prediction = model.predict([values])[0]

    return _clamp(prediction)