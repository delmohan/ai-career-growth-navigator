"""
Train the Job Readiness ML model.

Important:
This project uses a synthetic/demo dataset for portfolio purposes.
It should NOT be presented as a real hiring prediction system.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "job_readiness_model.joblib"


FEATURES = [
    "python",
    "machine_learning",
    "deep_learning",
    "llm",
    "rag",
    "agentic_ai",
    "cloud",
    "docker",
    "projects_count",
    "certifications_count",
    "experience_months",
]


def create_synthetic_dataset(
    n_samples: int = 300,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a synthetic dataset for the demo model."""

    rng = np.random.default_rng(random_state)

    data = pd.DataFrame(
        {
            "python": rng.integers(20, 101, n_samples),
            "machine_learning": rng.integers(0, 101, n_samples),
            "deep_learning": rng.integers(0, 101, n_samples),
            "llm": rng.integers(0, 101, n_samples),
            "rag": rng.integers(0, 101, n_samples),
            "agentic_ai": rng.integers(0, 101, n_samples),
            "cloud": rng.integers(0, 101, n_samples),
            "docker": rng.integers(0, 101, n_samples),
            "projects_count": rng.integers(0, 8, n_samples),
            "certifications_count": rng.integers(0, 6, n_samples),
            "experience_months": rng.integers(0, 37, n_samples),
        }
    )

    # Weighted synthetic target.
    # This is only for demonstrating the ML pipeline.
    score = (
        0.12 * data["python"]
        + 0.12 * data["machine_learning"]
        + 0.08 * data["deep_learning"]
        + 0.12 * data["llm"]
        + 0.12 * data["rag"]
        + 0.12 * data["agentic_ai"]
        + 0.07 * data["cloud"]
        + 0.05 * data["docker"]
        + 2.5 * data["projects_count"]
        + 1.5 * data["certifications_count"]
        + 0.35 * data["experience_months"]
    )

    noise = rng.normal(0, 5, n_samples)

    data["job_readiness"] = np.clip(
        score + noise,
        0,
        100,
    )

    return data


def train_model() -> None:
    """Train and save the Random Forest model."""

    df = create_synthetic_dataset()

    X = df[FEATURES]
    y = df["job_readiness"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    print(f"MAE: {mae:.2f}")
    print(f"R2: {r2:.3f}")

    importance = pd.Series(
        model.feature_importances_,
        index=FEATURES,
    ).sort_values(
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance)

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "mae": mae,
            "r2": r2,
        },
        MODEL_PATH,
    )

    print(
        f"\nModel saved to: {MODEL_PATH}"
    )


if __name__ == "__main__":
    train_model()