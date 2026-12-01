"""Snapshot source rows and detect changes between source versions."""

from __future__ import annotations

import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api.types import is_scalar

from palimpzest.core.data.dataset import Dataset
from palimpzest.core.data.iter_dataset import IterDataset
from palimpzest.semmv.models import DatasetDelta
from palimpzest.semmv.versioning import compute_row_hash, compute_source_version
from palimpzest.utils.hash_helpers import hash_for_serialized_dict


@dataclass
class SourceRow:
    """One source row together with its stable key and content hash."""

    source_key: str
    row_hash: str
    row: dict[str, Any]


@dataclass
class SourceSnapshot:
    """A deterministic versioned snapshot of one root source."""

    source_id: str
    source_key: str
    rows: tuple[SourceRow, ...]
    source_version: str

    @property
    def rows_by_key(self) -> dict[str, SourceRow]:
        """Return snapshot rows indexed by their stable source-key values."""
        return {row.source_key: row for row in self.rows}


def _type_repr(annotation: Any) -> str:
    """Return a canonical type string, dropping the ``| Any`` added by ``relax_schema``."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        members = {_type_repr(arg) for arg in typing.get_args(annotation) if arg is not Any}
        return " | ".join(sorted(members)) if members else "Any"
    if origin is not None:
        args = ", ".join(_type_repr(arg) for arg in typing.get_args(annotation))
        return f"{_type_repr(origin)}[{args}]"
    if isinstance(annotation, type):
        return f"{annotation.__module__}.{annotation.__qualname__}"
    return str(annotation)


def compute_schema_fingerprint(schema: type | None) -> str:
    """Identify a schema by its fields' names, types and descriptions; the class identity is ignored."""
    if schema is None:
        return "unknown"
    return hash_for_serialized_dict({
        name: {"type": _type_repr(field.annotation), "description": field.description}
        for name, field in schema.model_fields.items()
    })


def _get_single_root(dataset: Dataset) -> IterDataset:
    roots = dataset._get_root_datasets()
    if len(roots) != 1:
        raise ValueError(f"SemMV currently supports exactly one root dataset; found {len(roots)}.")

    root = next(iter(roots.values()))
    if not isinstance(root, IterDataset):
        raise TypeError(f"SemMV currently requires an IterDataset root; got {type(root).__name__}.")
    return root


def load_source_snapshot(dataset: Dataset, source_key: str) -> SourceSnapshot:
    """Read and hash every row from a query's single root ``IterDataset``."""
    if not isinstance(source_key, str) or not source_key.strip():
        raise ValueError("source_key is required.")

    root = _get_single_root(dataset)
    rows: list[SourceRow] = []
    seen_keys: set[str] = set()

    for index in range(len(root)):
        raw_row = root[index]
        if not isinstance(raw_row, Mapping):
            raise TypeError(f"Row {index} must be mapping-like, got {type(raw_row).__name__}.")

        row = dict(raw_row)
        if source_key not in row:
            raise ValueError(f"Row {index} is missing source key {source_key!r}.")

        source_key_value = row[source_key]
        if not is_scalar(source_key_value):
            raise TypeError(f"Source key values must be scalar; got {type(source_key_value).__name__}.")
        if pd.isna(source_key_value):
            raise ValueError(f"Row {index} has a null source key.")

        normalized_key = str(source_key_value)
        if not normalized_key.strip():
            raise ValueError(f"Row {index} has an empty source key.")
        if normalized_key in seen_keys:
            raise ValueError(f"Source key {normalized_key!r} is not unique.")

        seen_keys.add(normalized_key)
        rows.append(
            SourceRow(
                source_key=normalized_key,
                row_hash=compute_row_hash(row),
                row=row,
            )
        )

    rows.sort(key=lambda source_row: source_row.source_key)
    source_version = compute_source_version(
        source_id=root.id,
        source_key=source_key,
        row_versions=((row.source_key, row.row_hash) for row in rows),
    )

    return SourceSnapshot(
        source_id=root.id,
        source_key=source_key,
        rows=tuple(rows),
        source_version=source_version,
    )


def diff_source_snapshots(
    previous: SourceSnapshot,
    current: SourceSnapshot,
) -> DatasetDelta:
    """Classify inserted, deleted, updated, and unchanged source rows."""
    if previous.source_id != current.source_id:
        raise ValueError("Cannot diff different source datasets.")
    if previous.source_key != current.source_key:
        raise ValueError("Cannot diff snapshots with different source keys.")

    previous_rows = previous.rows_by_key
    current_rows = current.rows_by_key
    previous_keys = set(previous_rows)
    current_keys = set(current_rows)
    inserted_keys = sorted(current_keys - previous_keys)
    deleted_keys = sorted(previous_keys - current_keys)
    shared_keys = previous_keys & current_keys
    updated_keys = sorted(key for key in shared_keys if previous_rows[key].row_hash != current_rows[key].row_hash)
    unchanged_keys = sorted(shared_keys - set(updated_keys))

    return DatasetDelta(
        inserted_rows=[current_rows[key].row for key in inserted_keys],
        deleted_keys=deleted_keys,
        updated_rows=[current_rows[key].row for key in updated_keys],
        unchanged_keys=unchanged_keys,
    )
