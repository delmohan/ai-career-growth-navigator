"""
Vector store for the Career Growth Navigator RAG system.

Uses Sentence Transformers for embeddings and FAISS
for local similarity search.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_FILE = BASE_DIR / "knowledge_base" / "learning_resources.json"

MODEL_NAME = "all-MiniLM-L6-v2"


class LearningVectorStore:
    """Local FAISS vector store for learning resources."""

    def __init__(self) -> None:

        self.model = SentenceTransformer(
            MODEL_NAME
        )

        self.resources = self._load_resources()

        self.documents = [
            self._resource_to_text(resource)
            for resource in self.resources
        ]

        embeddings = self.model.encode(
            self.documents,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        self.embeddings = embeddings.astype(
            "float32"
        )

        dimension = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(self.embeddings)

    def _load_resources(self) -> list[dict]:
        """Load learning resources from JSON."""

        with KNOWLEDGE_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        return data["resources"]

    @staticmethod
    def _resource_to_text(resource: dict) -> str:
        """Convert a resource to searchable text."""

        topics = ", ".join(
            resource.get("topics", [])
        )

        return (
            f"Skill: {resource.get('skill', '')}. "
            f"Title: {resource.get('title', '')}. "
            f"Level: {resource.get('level', '')}. "
            f"Description: {resource.get('description', '')}. "
            f"Topics: {topics}. "
            f"Project: {resource.get('project', '')}."
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """Retrieve the most relevant resources."""

        if not query.strip():

            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            min(
                top_k,
                len(self.resources),
            ),
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0],
        ):

            if index < 0:
                continue

            resource = dict(
                self.resources[index]
            )

            resource["similarity_score"] = round(
                float(score),
                4,
            )

            results.append(resource)

        return results


_store: LearningVectorStore | None = None


def get_vector_store() -> LearningVectorStore:
    """Return a cached vector store."""

    global _store

    if _store is None:
        _store = LearningVectorStore()

    return _store