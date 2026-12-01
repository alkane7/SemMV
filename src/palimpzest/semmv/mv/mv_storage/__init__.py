"""SQLite storage of materialized-view rows and metadata."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "MaterializedViewMetadata": (
        "palimpzest.semmv.mv.mv_storage.models",
        "MaterializedViewMetadata",
    ),
    "MVStorageEngine": (
        "palimpzest.semmv.mv.mv_storage.storage",
        "MVStorageEngine",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
