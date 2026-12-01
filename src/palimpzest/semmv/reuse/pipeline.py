"""Find the reuse options of one semantic filter of a query.

``ReusePipeline`` runs the validation stages (structural match, embedding filter, relation judge with its
counterexample check) and passes the validated relations to the planner.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

from palimpzest.constants import Model
from palimpzest.query.optimizer.primitives import Group, LogicalExpression
from palimpzest.semmv.reuse.planning.reuse_planner import ReusePlanner
from palimpzest.semmv.reuse.types import (
    CurrentSource,
    ReusableView,
    ReuseOption,
    SemanticRelation,
)
from palimpzest.semmv.reuse.validation.embedding import (
    EmbeddingCandidateSelector,
    EmbeddingValidationError,
    LocalSentenceEmbedding,
)
from palimpzest.semmv.reuse.validation.relation import RelationJudge
from palimpzest.semmv.reuse.validation.structural import MaterializedViewMatcher

logger = logging.getLogger(__name__)


def openai_completion_fn(
    base_url: str,
    api_key: str = "local",
    timeout: float = 600.0,
    max_retries: int = 2,
    seed: int | None = 0,
) -> Callable[..., Any]:
    """Return a ``chat.completions.create``-compatible callable for an OpenAI-compatible server.

    ``seed`` is added to every request that does not set one.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("openai is required for an OpenAI-compatible judge endpoint.") from exc
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)

    def complete(**kwargs: Any) -> Any:
        if seed is not None:
            kwargs.setdefault("seed", seed)
        return client.chat.completions.create(**kwargs)

    return complete


class ReusePipeline:
    """Validate the stored views against a semantic filter and return every reuse option, without choosing one."""

    def __init__(
        self,
        embedding_model: Model | str,
        embedding_threshold: float,
        relation_judge_model: Model | str,
        embedding_fn: Callable[..., Any],
        relation_completion_fn: Callable[..., Any],
        relation_concurrency: int = 32,
        relation_witness_check: bool = True,
    ) -> None:
        self.relation_concurrency = max(1, int(relation_concurrency))
        self.matcher = MaterializedViewMatcher()
        self.embedding_selector = EmbeddingCandidateSelector(
            embedding_model=embedding_model,
            embedding_threshold=embedding_threshold,
            embedding_fn=embedding_fn,
        )
        self.relation_judge = RelationJudge(
            relation_judge_model=relation_judge_model,
            completion_fn=relation_completion_fn,
            witness_check=relation_witness_check,
        )
        self.planner = ReusePlanner()

    @classmethod
    def from_config(cls, config) -> ReusePipeline:
        """Build the pipeline from a ``SemMVConfig``."""
        model = config.embedding_model.value if isinstance(config.embedding_model, Model) else config.embedding_model
        embedding_fn = LocalSentenceEmbedding(model, config.embedding_device)
        judge_fn = openai_completion_fn(config.judge_base_url, os.environ.get(config.judge_api_key_env, "").strip() or "local")
        return cls(
            embedding_model=config.embedding_model,
            embedding_threshold=config.embedding_threshold,
            relation_judge_model=config.execution_judge_model,
            embedding_fn=embedding_fn,
            relation_completion_fn=judge_fn,
            relation_concurrency=config.relation_concurrency,
            relation_witness_check=config.relation_witness_check,
        )

    def analyze(
        self,
        expression: LogicalExpression,
        current_source: CurrentSource,
        views: Sequence[ReusableView],
        groups: dict[int, Group] | None = None,
    ) -> list[ReuseOption]:
        structural_matches = self.matcher.match(expression, current_source, views, groups)
        if not structural_matches:
            return []
        matched_views = [match.view for match in structural_matches]

        predicate = expression.operator.filter.filter_condition
        try:
            validated_views = self.embedding_selector.select(predicate, matched_views)
        except EmbeddingValidationError as exc:
            logger.warning("SemMV reuse analysis stopped after embedding validation failed: %s", exc)
            return []
        if not validated_views:
            return []
        results = self.relation_judge.judge_many(
            expression, validated_views, max_workers=self.relation_concurrency
        )
        # UNKNOWN: the relation call failed or returned a malformed answer.
        relation_matches = [
            result.match for result in results if result.match.relation is not SemanticRelation.UNKNOWN
        ]
        if not relation_matches:
            return []
        return self.planner.plan(
            current_source,
            relation_matches,
            structural_matches,
            target_expression=expression,
        )
