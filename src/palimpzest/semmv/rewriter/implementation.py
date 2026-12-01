"""Physical implementation rules for SemMV logical operators."""

from __future__ import annotations

from palimpzest.query.optimizer.primitives import LogicalExpression, PhysicalExpression
from palimpzest.query.optimizer.rules import ImplementationRule
from palimpzest.semmv.operators import MVScan, PhysicalMVScan


class MVScanImplementationRule(ImplementationRule):
    """Implement a logical materialized-view scan as ``PhysicalMVScan``."""

    @classmethod
    def matches_pattern(cls, logical_expression: LogicalExpression) -> bool:
        return isinstance(logical_expression.operator, MVScan)

    @classmethod
    def substitute(
        cls,
        logical_expression: LogicalExpression,
        **runtime_kwargs,
    ) -> set[PhysicalExpression]:
        return cls._perform_substitution(logical_expression, PhysicalMVScan, runtime_kwargs)


class _AnnotatedReuseImplementationRule(ImplementationRule):
    """Implement a subset, superset or exclusive reuse operator with the method ``partial_reuse_method``.

    The runtime arguments carry the ``SemMVConfig`` settings: the row judge (``semmv_reuse_model``), the method and,
    for "algo", its ``semmv_reuse_algo`` configuration.
    """

    _logical_name: str
    _physical_name: str

    @classmethod
    def matches_pattern(cls, logical_expression: LogicalExpression) -> bool:
        from palimpzest.semmv import operators

        return isinstance(logical_expression.operator, getattr(operators, cls._logical_name))

    @classmethod
    def substitute(cls, logical_expression: LogicalExpression, **runtime_kwargs) -> set[PhysicalExpression]:
        from palimpzest.semmv import operators
        from palimpzest.semmv.cost.costmodel import ALGO_REUSE_METHOD, DEFAULT_REUSE_METHOD, REUSE_METHODS
        from palimpzest.semmv.reuse.algo import algo_config_for

        method = runtime_kwargs.get("partial_reuse_method", DEFAULT_REUSE_METHOD)
        if method not in REUSE_METHODS:
            raise ValueError(f"Unsupported partial reuse method: {method!r}")
        reuse_model = runtime_kwargs.get("semmv_reuse_model")
        if reuse_model is None or not cls._model_matches_input(reuse_model, logical_expression):
            return set()
        api_key_env = runtime_kwargs.get("semmv_judge_api_key_env", "SEMMV_JUDGE_API_KEY")
        op_kwargs = {"api_key_env": api_key_env, "reuse_model": reuse_model}
        physical_name = cls._physical_name
        if method == ALGO_REUSE_METHOD:
            physical_name += "Algo"
            relation = logical_expression.operator.relation.name
            op_kwargs["algo"] = algo_config_for(runtime_kwargs.get("semmv_reuse_algo"), relation)
        else:
            op_kwargs["method"] = method
        return cls._perform_substitution(
            logical_expression, getattr(operators, physical_name), runtime_kwargs, op_kwargs,
        )


class PartialReuseImplementationRule(_AnnotatedReuseImplementationRule):
    """Implement ``PartialReuse`` (SUBSET)."""

    _logical_name = "PartialReuse"
    _physical_name = "PhysicalPartialReuse"


class SupersetReuseImplementationRule(_AnnotatedReuseImplementationRule):
    """Implement ``SupersetReuse`` (SUPERSET)."""

    _logical_name = "SupersetReuse"
    _physical_name = "PhysicalSupersetReuse"


class ExclusiveReuseImplementationRule(_AnnotatedReuseImplementationRule):
    """Implement ``ExclusiveReuse`` (EXCLUSIVE)."""

    _logical_name = "ExclusiveReuse"
    _physical_name = "PhysicalExclusiveReuse"
