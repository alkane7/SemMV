"""Shared data contracts for the SemMV pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from palimpzest.constants import Model
    from palimpzest.core.data.dataset import Dataset
else:
    Model = Any
    Dataset = Any


@dataclass
class DatasetDelta:
    """Classify row-level changes between two versions of one source."""

    inserted_rows: list[dict[str, Any]]
    deleted_keys: list[str]
    updated_rows: list[dict[str, Any]]
    unchanged_keys: list[str]

