"""Metadata of one stored materialized view."""

from __future__ import annotations

from dataclasses import dataclass, field

FULL_OUTPUT_MATERIALIZATION = "full_output"
ANNOTATED_MATERIALIZATION = "annotated"
MATERIALIZATIONS = frozenset({FULL_OUTPUT_MATERIALIZATION, ANNOTATED_MATERIALIZATION})


@dataclass(frozen=True)
class MaterializedViewMetadata:
    """Header of a stored view: its query id and the versions that tell whether its rows are current.

    The query itself is kept in QueryStore.
    """

    view_id: str
    query_id: str
    view_name: str
    view_version: str = "pending"
    source_versions: dict[str, str] = field(default_factory=dict)
    source_keys: dict[str, str] = field(default_factory=dict)
    output_schema_fingerprint: str = "unknown"
    row_count: int = 0
    readable: bool = True
    # "annotated": every source row plus a Boolean ``decision_field`` with the outcome of filter ``filter_node_id``.
    materialization: str = FULL_OUTPUT_MATERIALIZATION
    decision_field: str | None = None
    filter_node_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("view_id", "query_id", "view_name"):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} must be non-empty.")
        if self.materialization not in MATERIALIZATIONS:
            raise ValueError(f"Unknown materialization {self.materialization!r}.")
        if self.is_annotated:
            if not self.decision_field or not self.filter_node_id:
                raise ValueError("Annotated views require decision_field and filter_node_id.")
            if len(self.source_keys) != 1:
                raise ValueError("Annotated views require exactly one keyed source.")
        elif self.decision_field is not None or self.filter_node_id is not None:
            raise ValueError("decision_field and filter_node_id are only valid for annotated views.")
        unknown_key_sources = set(self.source_keys) - set(self.source_versions)
        if unknown_key_sources:
            raise ValueError(
                f"source_keys contains sources absent from source_versions: {sorted(unknown_key_sources)}."
            )

    @property
    def is_annotated(self) -> bool:
        return self.materialization == ANNOTATED_MATERIALIZATION

    @property
    def source_ids(self) -> list[str]:
        """Return the source ids in sorted order."""
        return sorted(self.source_versions)
