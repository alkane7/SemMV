"""Deterministic identifiers and content versions used by SemMV."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from palimpzest.utils.hash_helpers import hash_for_id


def canonical_json(value: Any) -> str:
    """Serialize a value deterministically before hashing it."""
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def compute_row_hash(row: Mapping[str, Any]) -> str:
    """Return a content hash for one source row."""
    return hash_for_id(canonical_json(dict(row)))


def compute_source_version(
    *,
    source_id: str,
    source_key: str,
    row_versions: Iterable[tuple[str, str]],
) -> str:
    """Return a version for a source from its stable keys and row hashes."""
    rows = sorted(row_versions, key=lambda item: item[0])
    payload = {
        "source_id": source_id,
        "source_key": source_key,
        "rows": [{"source_key": key, "row_hash": row_hash} for key, row_hash in rows],
    }
    return hash_for_id(canonical_json(payload))


