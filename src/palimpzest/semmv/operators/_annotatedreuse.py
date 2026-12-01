"""Base class of the logical subset, superset and exclusive reuse operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from palimpzest.core.elements.filters import Filter
from palimpzest.query.operators.logical import LogicalOperator

if TYPE_CHECKING:
    from palimpzest.semmv.reuse.types import SemanticRelation


class _AnnotatedReuse(LogicalOperator):
    """A semantic filter Q bound to one stored view whose predicate V has ``relation`` to Q."""

    _relation_name: str

    def __init__(
        self,
        filter: Filter,
        stored_predicate: str,
        relation: SemanticRelation,
        datasource: Any,
        view_id: str,
        view_version: str,
        source_key: str,
        filter_node_id: str,
        decision_field: str,
        desc: str | None = None,
        **kwargs,
    ) -> None:
        # Imported here to avoid a circular import.
        from palimpzest.semmv.reuse.types import SemanticRelation

        if relation is not SemanticRelation[self._relation_name]:
            raise ValueError(f"{type(self).__name__} currently supports only {self._relation_name}.")
        if (
            not isinstance(filter, Filter) or filter.filter_fn is not None
            or not isinstance(filter.filter_condition, str) or not filter.filter_condition.strip()
        ):
            raise ValueError(f"{type(self).__name__} requires a semantic query filter.")
        for name, value in {
            "stored_predicate": stored_predicate, "view_id": view_id,
            "view_version": view_version, "source_key": source_key,
            "filter_node_id": filter_node_id, "decision_field": decision_field,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if not hasattr(datasource, "id"):
            raise TypeError("datasource must expose an id attribute.")
        if kwargs.get("input_schema") is None:
            raise ValueError(f"{type(self).__name__} requires an input_schema.")

        super().__init__(**kwargs)
        self.filter = Filter(filter_condition=filter.filter_condition)
        self.stored_predicate = stored_predicate
        self.relation = relation
        self.datasource = datasource
        self.view_id = view_id
        self.view_version = view_version
        self.source_key = source_key
        self.filter_node_id = filter_node_id
        self.decision_field = decision_field
        self.desc = desc

    def __str__(self) -> str:
        return (
            f"{type(self).__name__}(Q={self.filter}, V={self.stored_predicate}, "
            f"relation={self.relation.value}, view={self.view_id}@{self.view_version})"
        )

    def get_logical_id_params(self) -> dict:
        return {
            "filter": self.filter,
            "stored_predicate": self.stored_predicate,
            "relation": self.relation,
            "view_id": self.view_id,
            "view_version": self.view_version,
            "source_key": self.source_key,
            "filter_node_id": self.filter_node_id,
            "decision_field": self.decision_field,
            "desc": self.desc,
            "depends_on": self.depends_on,
            **super().get_logical_id_params(),
        }

    def get_logical_op_params(self) -> dict:
        params = self.get_logical_id_params()
        params.pop("generated_fields")
        return {**params, "datasource": self.datasource, **super().get_logical_op_params()}
