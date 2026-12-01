"""Logical rewrite rule that adds view-based alternatives for a semantic filter.

The rule only applies reuse options that were validated before optimization; it makes no embedding or LLM call.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from palimpzest.core.elements.filters import Filter
from palimpzest.query.operators.logical import BaseScan, FilteredScan
from palimpzest.query.optimizer.primitives import Expression, Group, LogicalExpression
from palimpzest.query.optimizer.rules import TransformationRule
from palimpzest.semmv.operators import ExclusiveReuse, MVScan, PartialReuse, SupersetReuse
from palimpzest.semmv.reuse.types import ReuseOption, ReuseStrategy, SemanticRelation
from palimpzest.utils.hash_helpers import hash_for_id

ViewDatasourceResolver = Callable[[ReuseOption, type], Any]
logger = logging.getLogger(__name__)

_ANNOTATED_REUSE_OPERATORS = {
    SemanticRelation.SUBSET: PartialReuse,
    SemanticRelation.SUPERSET: SupersetReuse,
    SemanticRelation.EXCLUSIVE: ExclusiveReuse,
}


def _build_decision_filter(
    option: ReuseOption,
    datasource: Any,
    view_version: str | None = None,
):
    """Return a filter function that looks up the view's stored decision of a record by its source key."""
    key_field = option.source_key
    decision_field = option.view.annotation.decision_field
    decisions = {}
    for index in range(len(datasource)):
        row = datasource[index]
        decision = row[decision_field]
        if not isinstance(decision, bool):
            raise ValueError("MV decisions must be Boolean.")
        decisions[str(row[key_field])] = decision

    def filter_by_materialized_decision(record: dict) -> bool:
        return decisions[str(record[key_field])]

    header = option.view.metadata
    resolved_version = view_version or getattr(datasource, "view_version", header.view_version)
    filter_by_materialized_decision.__name__ = (
        f"semmv_decision_{hash_for_id(f'{header.view_id}@{resolved_version}')}"
    )
    from palimpzest.semmv.cost.costmodel import DECISION_LOOKUP_MARKER

    setattr(filter_by_materialized_decision, DECISION_LOOKUP_MARKER, True)
    # The query processor calls semmv_rebuild to rebuild this filter from a refreshed view version.
    filter_by_materialized_decision.semmv_view_id = header.view_id
    filter_by_materialized_decision.semmv_rebuild = (
        lambda new_datasource: _build_decision_filter(option, new_datasource, new_datasource.view_version)
    )
    return filter_by_materialized_decision


def _binding_id(option: ReuseOption, view_version: str) -> str:
    header = option.view.metadata
    return hash_for_id(json.dumps([
        option.target_expr_id, header.view_id, view_version,
        option.source_key, option.view.annotation.filter_node_id,
        option.view.annotation.decision_field, option.relation.value,
    ]))


def _bound_input_path(option, datasource, binding, view_version, groups, pending_groups):
    """Copy the filter's input path into new groups whose root is an ``MVScan`` of this view."""
    rewritten, created = set(), set()
    input_group_ids = []
    for index, step in enumerate(option.input_path):
        original = step.expression
        operator = (
            MVScan(
                datasource=datasource,
                mv_name=option.view.metadata.view_name,
                view_id=option.view.metadata.view_id,
                view_version=view_version,
                output_schema=original.operator.output_schema,
            )
            if index == 0 else original.operator.copy()
        )
        properties = deepcopy(step.properties)
        # The step index keeps repeated operators of one path in distinct groups.
        properties["rewrite_binding"] = {f"semmv:{binding}:{index}"}
        group = Group([], dict(step.fields), properties)
        existing = groups.get(group.group_id) or pending_groups.get(group.group_id)
        if existing is not None:
            group = existing
        else:
            created.add(group)
            pending_groups[group.group_id] = group
        expression = LogicalExpression(
            operator=operator,
            input_group_ids=list(input_group_ids),
            input_fields=dict(original.input_fields),
            depends_on_field_names=set(original.depends_on_field_names),
            generated_fields=dict(original.generated_fields),
            group_id=group.group_id,
            rewrite_binding=binding,
        )
        rewritten.add(expression)
        input_group_ids = [group.group_id]
    return rewritten, created, input_group_ids


class MaterializedViewRewriteRule(TransformationRule):
    """Add the validated view-based alternatives of a semantic filter to its memo group."""

    @classmethod
    def is_exploration_rule(cls) -> bool:
        return False

    @classmethod
    def matches_pattern(cls, logical_expression: Expression) -> bool:
        operator = logical_expression.operator
        if logical_expression.rewrite_binding is not None or not isinstance(operator, FilteredScan):
            return False

        filter_obj = operator.filter
        predicate = filter_obj.filter_condition
        return filter_obj.filter_fn is None and isinstance(predicate, str) and bool(predicate.strip())

    @classmethod
    def substitute(
        cls,
        logical_expression: LogicalExpression,
        groups: dict[int, Group],
        expressions: dict[int, Expression],
        *,
        reuse_options: Sequence[ReuseOption] = (),
        reuse_options_by_expr_id: Mapping[int, Sequence[ReuseOption]] | None = None,
        datasource_resolver: ViewDatasourceResolver | None = None,
        **kwargs: Any,
    ) -> tuple[set[LogicalExpression], set[Group]]:
        """Return the new expressions and groups of every reuse option that targets this expression.

        Each option copies the filter's input path onto an ``MVScan`` of its view, then applies a decision-lookup
        filter (equivalent) or a ``PartialReuse``, ``SupersetReuse`` or ``ExclusiveReuse`` operator.
        """
        del expressions, kwargs

        if not cls.matches_pattern(logical_expression):
            return set(), set()

        expression_options = (
            reuse_options
            if reuse_options_by_expr_id is None
            else reuse_options_by_expr_id.get(logical_expression.expr_id, ())
        )
        eligible_options = [
            option
            for option in expression_options
            if option.strategy is ReuseStrategy.ANNOTATED_SOURCE_REWRITE
            and (option.relation is SemanticRelation.EQUIVALENT or option.relation in _ANNOTATED_REUSE_OPERATORS)
            and option.target_expr_id == logical_expression.expr_id
            and option.target_group_id == logical_expression.group_id
            and option.target_input_group_ids == tuple(logical_expression.input_group_ids)
        ]
        if not eligible_options:
            return set(), set()
        if datasource_resolver is None:
            raise ValueError("datasource_resolver is required when reuse options are available.")

        group = groups[logical_expression.group_id]
        rewritten_expressions: set[LogicalExpression] = set()
        rewritten_groups: set[Group] = set()
        pending_groups: dict[int, Group] = {}
        for option in eligible_options:
            header = option.view.metadata
            if option.view.annotation is None or not option.source_key:
                continue
            try:
                path = option.input_path
                if (
                    not path or not isinstance(path[0].expression.operator, BaseScan)
                    or path[0].expression.input_group_ids
                    or path[0].expression.group_id != option.source_group_id
                    or (path[-1].expression.group_id,) != option.target_input_group_ids
                    or any(
                        step.expression.input_group_ids != [previous.expression.group_id]
                        for previous, step in zip(path, path[1:])
                    )
                ):
                    continue
                schema = path[0].expression.operator.output_schema
                datasource = datasource_resolver(option, schema)
                resolved_view_version = datasource.view_version
                binding = _binding_id(option, resolved_view_version)
                if any(e.rewrite_binding == binding for e in group.logical_expressions):
                    continue
                decision_fn = (
                    _build_decision_filter(option, datasource, resolved_view_version)
                    if option.relation is SemanticRelation.EQUIVALENT else None
                )
                if option.relation in _ANNOTATED_REUSE_OPERATORS:
                    target = logical_expression.operator
                    operator_class = _ANNOTATED_REUSE_OPERATORS[option.relation]
                    reuse_operator = operator_class(
                        filter=target.filter,
                        desc=target.desc,
                        stored_predicate=option.view.filter_node.semantic_params["predicate"],
                        relation=option.relation,
                        datasource=datasource,
                        view_id=header.view_id,
                        view_version=resolved_view_version,
                        source_key=option.source_key,
                        filter_node_id=option.view.annotation.filter_node_id,
                        decision_field=option.view.annotation.decision_field,
                        input_schema=target.input_schema,
                        output_schema=target.output_schema,
                        depends_on=sorted(logical_expression.depends_on_field_names),
                    )
            except Exception as exc:  # noqa: BLE001 - a failed option is skipped
                logger.warning(
                    "Skipping SemMV %s@%s because its datasource could not be resolved: %s",
                    header.view_id,
                    header.view_version,
                    exc,
                )
                continue
            path_expressions, path_groups, input_group_ids = _bound_input_path(
                option, datasource, binding, resolved_view_version, groups, pending_groups,
            )
            rewritten_expressions.update(path_expressions)
            rewritten_groups.update(path_groups)

            if option.relation in _ANNOTATED_REUSE_OPERATORS:
                operator = reuse_operator
                dependencies = set(reuse_operator.depends_on)
            else:
                operator = FilteredScan(
                    filter=Filter(
                        filter_condition=logical_expression.operator.filter.filter_condition,
                        filter_fn=decision_fn,
                    ),
                    # The description makes the operator id differ from the original filter's.
                    desc=(
                        f"SemMV decision {header.view_id}@{resolved_view_version}"
                        f" keys={(option.source_key,)!r} field={option.view.annotation.decision_field!r}"
                    ),
                    input_schema=logical_expression.operator.input_schema,
                    output_schema=logical_expression.operator.output_schema,
                    depends_on=[option.source_key],
                )
                dependencies = {option.source_key}
            rewritten_expressions.add(
                LogicalExpression(
                    operator=operator,
                    input_group_ids=input_group_ids,
                    input_fields=dict(logical_expression.input_fields),
                    depends_on_field_names=dependencies,
                    generated_fields=dict(logical_expression.generated_fields),
                    group_id=group.group_id,
                    rewrite_binding=binding,
                )
            )

        return rewritten_expressions, rewritten_groups
