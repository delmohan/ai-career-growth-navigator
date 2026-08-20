"""
Provider-agnostic LLM client.

Wraps either ChatGroq or ChatOpenAI depending on Settings.llm_provider,
so the rest of the app (agents) never needs to know which provider is active.
"""
from __future__ import annotations

from functools import lru_cache

from utils.config import Settings, load_settings


def _build_chat_model(settings: Settings):
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.3,
        )
    elif settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=0.3,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


@lru_cache(maxsize=1)
def get_llm():
    """Return a cached chat-model instance configured from environment settings."""
    settings = load_settings()
    return _build_chat_model(settings)


def test_llm_connection() -> str:
    """Simple smoke test used by the Streamlit sidebar to confirm the LLM works."""
    llm = get_llm()
    response = llm.invoke("Reply with exactly one word: OK")
    return response.content if hasattr(response, "content") else str(response)
