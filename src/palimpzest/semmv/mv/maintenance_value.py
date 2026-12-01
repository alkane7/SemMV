"""Maintenance-value score of a materialized view, a pure function of its workload-window history."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp2, isfinite


@dataclass(frozen=True)
class MaintenanceValueInput:
    """Workload history of one view, from which the value of maintaining it in the next window is predicted.

    The two count tuples hold one entry per completed workload window, aligned and newest first. The two
    cost tuples are samples whose means give the saving per reuse and the maintenance cost per update.
    """

    reuse_counts: tuple[int, ...]
    update_counts: tuple[int, ...]
    half_life_windows: float
    reexecution_saving_per_reuse_usd: tuple[float, ...]
    maintenance_cost_per_update_usd: tuple[float, ...]


@dataclass(frozen=True)
class AutomaticMaintenanceValueScore:
    """Maintenance-value score of one view, with the predictions and window weights it was computed from."""

    score_usd: float
    predicted_reuse_count: float
    predicted_update_count: float
    predicted_saving_usd: float
    predicted_maintenance_cost_usd: float
    weights: tuple[float, ...]


def calculate_maintenance_value_score(value_input: MaintenanceValueInput) -> AutomaticMaintenanceValueScore:
    """Score = predicted reuses * mean saving per reuse - predicted updates * mean maintenance cost per update.

    The predicted counts are averages over the windows, weighted by ``2 ** (-age / half_life_windows)``; the
    score is zero without history.
    """
    _validate_input(value_input)

    if not value_input.reuse_counts:
        return AutomaticMaintenanceValueScore(
            score_usd=0.0,
            predicted_reuse_count=0.0,
            predicted_update_count=0.0,
            predicted_saving_usd=0.0,
            predicted_maintenance_cost_usd=0.0,
            weights=(),
        )

    weights = tuple(
        exp2(-window_age / value_input.half_life_windows)
        for window_age in range(len(value_input.reuse_counts))
    )
    weight_sum = sum(weights)
    predicted_reuses = sum(
        weight * count for weight, count in zip(weights, value_input.reuse_counts)
    ) / weight_sum
    predicted_updates = sum(
        weight * count for weight, count in zip(weights, value_input.update_counts)
    ) / weight_sum
    # Without samples a unit cost is zero.
    avg_reexecution_saving_per_reuse_usd = _average(
        value_input.reexecution_saving_per_reuse_usd
    )
    avg_maintenance_cost_per_update_usd = _average(
        value_input.maintenance_cost_per_update_usd
    )

    predicted_saving = predicted_reuses * avg_reexecution_saving_per_reuse_usd
    predicted_cost = predicted_updates * avg_maintenance_cost_per_update_usd

    return AutomaticMaintenanceValueScore(
        score_usd=predicted_saving - predicted_cost,
        predicted_reuse_count=predicted_reuses,
        predicted_update_count=predicted_updates,
        predicted_saving_usd=predicted_saving,
        predicted_maintenance_cost_usd=predicted_cost,
        weights=weights,
    )


def _validate_input(value_input: MaintenanceValueInput) -> None:
    if len(value_input.reuse_counts) != len(value_input.update_counts):
        raise ValueError("reuse_counts and update_counts must contain the same windows.")
    if not isfinite(value_input.half_life_windows) or value_input.half_life_windows <= 0.0:
        raise ValueError("half_life_windows must be finite and positive.")

    cost_samples = (
        value_input.reexecution_saving_per_reuse_usd,
        value_input.maintenance_cost_per_update_usd,
    )
    if any(not isinstance(samples, tuple) for samples in cost_samples):
        raise ValueError("Cost samples must be tuples.")
    if any(
        not isinstance(cost, (int, float))
        or isinstance(cost, bool)
        or not isfinite(cost)
        or cost < 0.0
        for samples in cost_samples
        for cost in samples
    ):
        raise ValueError("Cost samples must contain finite, non-negative numbers.")
    if any(not isinstance(count, int) or isinstance(count, bool) or count < 0 for count in value_input.reuse_counts):
        raise ValueError("reuse_counts must contain non-negative integers.")
    if any(
        not isinstance(count, int) or isinstance(count, bool) or count < 0
        for count in value_input.update_counts
    ):
        raise ValueError("update_counts must contain non-negative integers.")


def _average(samples: tuple[float, ...]) -> float:
    """Mean of the samples, or zero when there are none."""
    return sum(samples) / len(samples) if samples else 0.0
