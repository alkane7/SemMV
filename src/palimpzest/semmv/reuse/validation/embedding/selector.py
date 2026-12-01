"""Embedding filter: keep the views whose predicate is similar to the query predicate."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from palimpzest.constants import Model
from palimpzest.semmv.reuse.types import ReusableView


class EmbeddingValidationError(RuntimeError):
    """Raised when the query predicate cannot be embedded."""


@dataclass(frozen=True, slots=True)
class EmbeddingCandidate:
    """A structurally matched view and its predicate cosine similarity."""

    view: ReusableView
    similarity: float


class EmbeddingCandidateSelector:
    """Keep the views whose predicate has a cosine similarity to the query predicate of at least the threshold.

    Embeddings are cached by predicate text for the lifetime of the selector.
    """

    def __init__(
        self,
        embedding_model: Model | str,
        embedding_threshold: float,
        embedding_fn: Callable[..., Any],
    ) -> None:
        if not embedding_model:
            raise ValueError("embedding_model must be configured.")
        if not -1.0 <= embedding_threshold <= 1.0:
            raise ValueError("embedding_threshold must be between -1.0 and 1.0.")
        self.embedding_model = embedding_model
        self.embedding_threshold = embedding_threshold
        self._embedding_fn = embedding_fn
        self._cache: dict[str, tuple[list[float], float]] = {}

    def _cached(self, text: str) -> tuple[list[float], float]:
        """Return the embedding of ``text`` and its norm, from the cache when present."""
        hit = self._cache.get(text)
        if hit is None:
            embedding = self._extract_embedding(self._generate_embedding(text))
            norm = self._embedding_norm(embedding)
            if norm is None or norm == 0.0:
                raise EmbeddingValidationError("The embedding API returned an invalid or zero-vector embedding.")
            hit = (embedding, norm)
            self._cache[text] = hit
        return hit

    def select(self, predicate: str, views: Sequence[ReusableView]) -> list[ReusableView]:
        return [
            candidate.view
            for candidate in self.evaluate(predicate, views)
            if candidate.similarity >= self.embedding_threshold
        ]

    def evaluate(self, predicate: str, views: Sequence[ReusableView]) -> list[EmbeddingCandidate]:
        """Return the similarity of every view whose predicate could be embedded, without applying the threshold."""
        if not views:
            return []
        if not isinstance(predicate, str) or not predicate.strip():
            raise EmbeddingValidationError("The current predicate must be a non-empty string.")

        try:
            query_embedding, query_norm = self._cached(predicate)
        except Exception as exc:
            if isinstance(exc, EmbeddingValidationError):
                raise
            raise EmbeddingValidationError("Failed to generate the current predicate embedding.") from exc

        candidates: list[EmbeddingCandidate] = []
        for view in views:
            try:
                stored_embedding, stored_norm = self._cached(view.filter_node.semantic_params["predicate"])
            except Exception:
                continue
            if len(stored_embedding) != len(query_embedding):
                continue

            similarity = math.fsum(
                query_value * stored_value
                for query_value, stored_value in zip(query_embedding, stored_embedding, strict=True)
            ) / (query_norm * stored_norm)
            if not math.isfinite(similarity):
                continue
            similarity = max(-1.0, min(1.0, similarity))
            candidates.append(EmbeddingCandidate(view=view, similarity=similarity))
        return candidates

    def _generate_embedding(self, predicate: str) -> Any:
        model_name = self.embedding_model.value if isinstance(self.embedding_model, Model) else self.embedding_model
        return self._embedding_fn(model=model_name, input=predicate)

    @classmethod
    def _extract_embedding(cls, response: Any) -> list[float]:
        try:
            data = response["data"] if isinstance(response, dict) else response.data
            first_item = data[0]
            raw_embedding = first_item["embedding"] if isinstance(first_item, dict) else first_item.embedding
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise EmbeddingValidationError("The embedding API returned a malformed response.") from exc

        embedding = cls._valid_embedding(raw_embedding)
        if embedding is None:
            raise EmbeddingValidationError("The embedding API returned an invalid embedding.")
        return embedding

    @staticmethod
    def _valid_embedding(value: Any) -> list[float] | None:
        if not isinstance(value, (list, tuple)) or not value:
            return None
        embedding: list[float] = []
        for component in value:
            if isinstance(component, bool) or not isinstance(component, (int, float)):
                return None
            numeric_component = float(component)
            if not math.isfinite(numeric_component):
                return None
            embedding.append(numeric_component)
        return embedding

    @staticmethod
    def _embedding_norm(embedding: list[float]) -> float | None:
        try:
            norm = math.sqrt(math.fsum(component * component for component in embedding))
        except (OverflowError, ValueError):
            return None
        return norm if math.isfinite(norm) else None
