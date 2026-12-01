"""Structural match: the views whose source matches the source of a query's semantic filter."""
import logging
from copy import deepcopy
from dataclasses import replace

from palimpzest.query.operators.logical import FilteredScan
from palimpzest.query.optimizer.primitives import LogicalExpression
from palimpzest.semmv.reuse.plan_scope import same_node, source_path
from palimpzest.semmv.reuse.types import ReuseStrategy, RewritePathStep, StructuralMatch

logger = logging.getLogger(__name__)


class MaterializedViewMatcher:
    def match(self, expression, current_source, views, groups=None):
        op = expression.operator
        if (
            groups is None or not isinstance(op, FilteredScan)
            or op.filter.filter_fn is not None
            or not isinstance(op.filter.filter_condition, str)
            or not op.filter.filter_condition.strip()
        ):
            return []
        path = source_path(expression, groups)
        if not path:
            return []
        matches = []
        for view in views:
            try:
                match = self._match(expression, path, current_source, view)
                if match is not None:
                    steps = []
                    for original in reversed(path[1:]):
                        snapshot = LogicalExpression(
                            operator=original.operator.copy(),
                            input_group_ids=list(original.input_group_ids),
                            input_fields=dict(original.input_fields),
                            depends_on_field_names=set(original.depends_on_field_names),
                            generated_fields=dict(original.generated_fields),
                            group_id=original.group_id,
                        )
                        group = groups[original.group_id]
                        steps.append(RewritePathStep(snapshot, dict(group.fields), deepcopy(group.properties)))
                    matches.append(replace(match, input_path=tuple(steps)))
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                logger.warning("Skipping malformed MV candidate: %s", exc)
        return matches

    def _match(self, expression, path, source, view):
        header, query = view.metadata, view.query
        if (
            not header.readable or header.query_id != query.query_id
            or set(header.source_versions) != {source.source_id}
            or query.source_ids != [source.source_id]
            or query.source_schema_fingerprints != {source.source_id: source.schema_fingerprint}
        ):
            return None
        target = view.filter_node
        if (
            target.operator_name != expression.operator.logical_op_name()
            or target.structural_params.get("filter_kind") != "semantic"
            or not target.semantic_params.get("predicate", "").strip()
        ):
            return None
        # Only a view whose query is one semantic filter over the source is supported.
        if (
            view.annotation is None
            or not view.annotation.decision_field
            or target.node_id != query.output_node_id
            or len(query.nodes) != 2 or len(target.input_node_ids) != 1
            or not source.source_key
        ):
            return None
        root = query.get_node(target.input_node_ids[0])
        if (
            root.input_node_ids or not same_node(path[-1].operator, root)
            or target.input_schema != root.output_schema
        ):
            return None
        dependencies = (
            {field.split(".")[-1] for field in target.depends_on}
            if target.depends_on else set(path[-1].operator.output_schema.model_fields)
        )
        if not dependencies or dependencies != set(expression.depends_on_field_names):
            return None
        required = dependencies | {source.source_key}
        if any(not required.issubset(item.operator.output_schema.model_fields) for item in path):
            return None
        return StructuralMatch(view, ReuseStrategy.ANNOTATED_SOURCE_REWRITE, path[-1].group_id)
