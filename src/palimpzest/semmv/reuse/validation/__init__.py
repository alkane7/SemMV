"""Validation of the views a semantic filter of a query may reuse, one sub-package per stage.

1. ``structural``: views whose source matches the source of the query's semantic filter;
2. ``embedding``: views whose predicate is close to the query predicate (cosine similarity >= threshold);
3. ``relation``: the LLM relation judge and the counterexample check that follows it.
"""

from palimpzest.semmv.reuse.validation.embedding import (
    EmbeddingCandidate,
    EmbeddingCandidateSelector,
    EmbeddingValidationError,
    LocalSentenceEmbedding,
)
from palimpzest.semmv.reuse.validation.relation import RelationJudge, RelationJudgeResult
from palimpzest.semmv.reuse.validation.structural import MaterializedViewMatcher

__all__ = [
    "EmbeddingCandidate",
    "EmbeddingCandidateSelector",
    "EmbeddingValidationError",
    "LocalSentenceEmbedding",
    "MaterializedViewMatcher",
    "RelationJudge",
    "RelationJudgeResult",
]
