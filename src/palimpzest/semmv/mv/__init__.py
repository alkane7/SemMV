"""Materialized views: storage, access and maintenance.

Public objects are imported lazily, on first attribute access.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AppliedReuseRecord": ("palimpzest.semmv.mv.reuse_history", "AppliedReuseRecord"),
    "AutoMaintenanceSelector": ("palimpzest.semmv.mv.maintenance", "AutoMaintenanceSelector"),
    "AutomaticMaintenanceValueScore": ("palimpzest.semmv.mv.maintenance_value", "AutomaticMaintenanceValueScore"),
    "BackgroundMaintenanceJob": ("palimpzest.semmv.mv.maintenance_worker", "BackgroundMaintenanceJob"),
    "BackgroundMaintenanceMetric": ("palimpzest.semmv.mv.maintenance_metrics", "BackgroundMaintenanceMetric"),
    "BackgroundMaintenanceMetrics": ("palimpzest.semmv.mv.maintenance_metrics", "BackgroundMaintenanceMetrics"),
    "BackgroundMaintenanceOutcome": ("palimpzest.semmv.mv.maintenance_worker", "BackgroundMaintenanceOutcome"),
    "BackgroundMaintenanceSummary": ("palimpzest.semmv.mv.maintenance_metrics", "BackgroundMaintenanceSummary"),
    "LazyMaintenanceSelector": ("palimpzest.semmv.mv.maintenance", "LazyMaintenanceSelector"),
    "MaintenanceAction": ("palimpzest.semmv.mv.maintenance", "MaintenanceAction"),
    "MaintenanceContext": ("palimpzest.semmv.mv.maintenance", "MaintenanceContext"),
    "MaintenanceDecision": ("palimpzest.semmv.mv.maintenance", "MaintenanceDecision"),
    "MaintenanceExperimentSummary": (
        "palimpzest.semmv.mv.maintenance_metrics",
        "MaintenanceExperimentSummary",
    ),
    "MaintenanceScore": ("palimpzest.semmv.mv.maintenance", "MaintenanceScore"),
    "MaintenanceSelector": ("palimpzest.semmv.mv.maintenance", "MaintenanceSelector"),
    "MaintenanceTimingMode": ("palimpzest.semmv.mv.maintenance_worker", "MaintenanceTimingMode"),
    "MaintenanceValueInput": ("palimpzest.semmv.mv.maintenance_value", "MaintenanceValueInput"),
    "MaterializedViewDataset": ("palimpzest.semmv.mv.dataset", "MaterializedViewDataset"),
    "MaterializedViewPipeline": ("palimpzest.semmv.mv.pipeline", "MaterializedViewPipeline"),
    "MVManager": ("palimpzest.semmv.mv.mv_manager", "MVManager"),
    "MVStorageEngine": ("palimpzest.semmv.mv.mv_storage", "MVStorageEngine"),
    "PrototypeDeltaMaintenanceSelector": ("palimpzest.semmv.mv.maintenance", "PrototypeDeltaMaintenanceSelector"),
    "ReuseHistoryManager": ("palimpzest.semmv.mv.reuse_history", "ReuseHistoryManager"),
    "MaintenanceWorker": ("palimpzest.semmv.mv.maintenance_worker", "MaintenanceWorker"),
    "ViewAccessCoordinator": ("palimpzest.semmv.mv.view_access", "ViewAccessCoordinator"),
    "ViewMaintenanceResult": ("palimpzest.semmv.mv.mv_manager", "ViewMaintenanceResult"),
    "ViewMaintenanceUnavailableError": ("palimpzest.semmv.mv.view_access", "ViewMaintenanceUnavailableError"),
    "calculate_maintenance_value_score": (
        "palimpzest.semmv.mv.maintenance_value",
        "calculate_maintenance_value_score",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Import a public object on first access and cache it in the module."""
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
