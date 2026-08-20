"""
Central configuration loader for AI Career Growth Navigator.

Reads all settings from environment variables (.env file). No secrets
are hard-coded anywhere in the codebase.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # loads variables from a .env file in the project root, if present


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    groq_api_key: str | None
    groq_model: str
    openai_api_key: str | None
    openai_model: str
    embeddings_provider: str
    max_resume_size_mb: int


def _get_bool_env(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    """Load and validate settings. Raises ConfigError if the selected
    LLM provider is missing its API key."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

    settings = Settings(
        llm_provider=provider,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        embeddings_provider=os.getenv("EMBEDDINGS_PROVIDER", "local").strip().lower(),
        max_resume_size_mb=int(os.getenv("MAX_RESUME_SIZE_MB", "5")),
    )

    if settings.llm_provider == "groq" and not settings.groq_api_key:
        raise ConfigError(
            "LLM_PROVIDER is set to 'groq' but GROQ_API_KEY is missing. "
            "Add it to your .env file (see .env.example)."
        )
    if settings.llm_provider == "openai" and not settings.openai_api_key:
        raise ConfigError(
            "LLM_PROVIDER is set to 'openai' but OPENAI_API_KEY is missing. "
            "Add it to your .env file (see .env.example)."
        )
    if settings.llm_provider not in {"groq", "openai"}:
        raise ConfigError(
            f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use 'groq' or 'openai'."
        )

    return settings
