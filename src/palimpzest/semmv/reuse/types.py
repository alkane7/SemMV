"""Data types passed between validation, planning and the rewrite rules."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo

    from palimpzest.query.optimizer.primitives import LogicalExpression

from palimpzest.semmv.mv.mv_storage.models import MaterializedViewMetadata
from palimpzest.semmv.mv.query_store import StoredQuery


@dataclass(frozen=True)
class CurrentSource:
    source_id: str
    source_version: str
    schema_fingerprint: str
    source_key: str | None = None


@dataclass(frozen=True)
class AnnotatedSource:
    """Layout of a view that holds every source row in source order with a Boolean decision of its filter."""

    filter_node_id: str
    decision_field: str


@dataclass(frozen=True)
class ReusableView:
    metadata: MaterializedViewMetadata
    query: StoredQuery
    # None: the view cannot be reused.
    annotation: AnnotatedSource | None = None

    @property
    def filter_node(self):
        node_id = self.annotation.filter_node_id if self.annotation else self.query.output_node_id
        return self.query.get_node(node_id)


class SemanticRelation(str, Enum):
    EQUIVALENT = "equivalent"
    SUPERSET = "superset"
    SUBSET = "subset"
    EXCLUSIVE = "exclusive"
    INDEPENDENT = "independent"
    UNKNOWN = "unknown"


class ReuseStrategy(str, Enum):
    ANNOTATED_SOURCE_REWRITE = "annotated_source_rewrite"


@dataclass(frozen=True)
class RelationMatch:
    view: ReusableView
    relation: SemanticRelation


@dataclass(frozen=True)
class RewritePathStep:
    """Copy of one expression on the filter's input path, with the fields and properties of its group."""

    expression: LogicalExpression
    fields: dict[str, FieldInfo]
    properties: dict[str, set[str]]


@dataclass(frozen=True)
class StructuralMatch:
    view: ReusableView
    strategy: ReuseStrategy
    source_group_id: int | None = None
    input_path: tuple[RewritePathStep, ...] = ()


@dataclass(frozen=True)
class ReuseOption:
    view: ReusableView
    strategy: ReuseStrategy
    target_expr_id: int
    target_group_id: int
    target_input_group_ids: tuple[int, ...]
    source_group_id: int | None = None
    source_key: str | None = None
    input_path: tuple[RewritePathStep, ...] = ()
    relation: SemanticRelation = SemanticRelation.EQUIVALENT
    source_id: str | None = None
    source_version: str | None = None
