"""Find the path from a query expression to its source, and compare its operators with the nodes of a stored query."""
from types import SimpleNamespace

from palimpzest.query.operators.logical import BaseScan, Distinct, FilteredScan, LimitScan, Project
from palimpzest.semmv.mv.query_store import QueryStore

SAFE_OPERATORS = (BaseScan, FilteredScan, LimitScan, Project, Distinct)


def source_path(expression, groups):
    """Return the unary chain of expressions from ``expression`` down to its base scan, or [] if unsupported."""
    path, seen = [], set()
    while True:
        if expression.expr_id in seen or not isinstance(expression.operator, SAFE_OPERATORS):
            return []
        seen.add(expression.expr_id)
        path.append(expression)
        if isinstance(expression.operator, BaseScan):
            return path if not expression.input_group_ids else []
        if len(expression.input_group_ids) != 1:
            return []
        group = groups.get(expression.input_group_ids[0])
        if group is None or len(group.logical_expressions) != 1:
            return []
        expression = next(iter(group.logical_expressions))


def find_base_source_group(group_id, groups, visiting):
    group = groups.get(group_id)
    if group is None or len(group.logical_expressions) != 1:
        return None
    path = source_path(next(iter(group.logical_expressions)), groups)
    return path[-1].group_id if path else None


def node_description(operator):
    """Describe an operator in the form ``QueryStore`` stores a query node."""
    node = SimpleNamespace(_operator=operator, _sources=[])
    return QueryStore._node_metadata(node, {id(node): "current"})


def same_node(operator, stored):
    """Whether a query operator matches a stored query node; filters with a Python function never match."""
    current = node_description(operator)
    if isinstance(operator, FilteredScan) and operator.filter.filter_fn is not None:
        return False
    if stored.structural_params.get("filter_kind") == "callable":
        return False
    return (
        current.operator_name == stored.operator_name
        and current.input_schema == stored.input_schema
        and current.output_schema == stored.output_schema
        and {x.split(".")[-1] for x in current.depends_on}
        == ({x.split(".")[-1] for x in stored.depends_on}
            if stored.depends_on else
            set(operator.input_schema.model_fields) if operator.input_schema else set())
        and current.structural_params == stored.structural_params
        and current.semantic_params == stored.semantic_params
    )

