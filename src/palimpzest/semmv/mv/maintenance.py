"""Maintenance policies: selectors that choose the maintenance action of a view (lazy, eager, history-based)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from palimpzest.semmv.models import DatasetDelta
from palimpzest.semmv.mv.maintenance_value import (
    MaintenanceValueInput,
    calculate_maintenance_value_score,
)
from palimpzest.semmv.mv.mv_storage import MaterializedViewMetadata
from palimpzest.semmv.mv.query_store import StoredQuery


class MaintenanceAction(str, Enum):
    """What to do with a view: nothing, re-evaluate the changed rows by key, or re-evaluate every row."""

    NOOP = "noop"
    KEYED_REFRESH = "keyed_refresh"
    FULL_REFRESH = "full_refresh"


@dataclass(frozen=True)
class MaintenanceContext:
    """Input of a selector: the view, its query, the current source versions and the view's workload history.

    The history tuples hold one value per completed workload window.
    """

    view: MaterializedViewMetadata
    query: StoredQuery
    current_source_versions: dict[str, str]
    source_deltas: dict[str, DatasetDelta] | None = None
    reuse_history: tuple[int, ...] = ()
    update_history: tuple[int, ...] = ()
    reuse_saving_history_usd: tuple[float, ...] = ()
    maintenance_cost_history_usd: tuple[float, ...] = ()
    maintenance_cost_per_update_usd: tuple[float, ...] = ()
    maintenance_count: int = 0

    @property
    def changed_source_ids(self) -> frozenset[str]:
        return frozenset(
            source_id
            for source_id, version in self.current_source_versions.items()
            if self.view.source_versions.get(source_id) != version
        )

    @property
    def operator_names(self) -> tuple[str, ...]:
        return tuple(self.query.operator_names)

    @property
    def is_multi_source(self) -> bool:
        return len(self.query.source_ids) > 1


@dataclass(frozen=True)
class MaintenanceDecision:
    """The action a selector chose and the reason, which is logged."""

    action: MaintenanceAction
    reason: str

@dataclass(frozen=True)
class MaintenanceScore:
    """Maintenance-value score of a view in USD, and the predictions it is computed from."""

    total: float
    components: dict[str, float]


class MaintenanceSelector(Protocol):
    """Interface of a maintenance policy: choose an action for one view without side effects."""

    def select(self, context: MaintenanceContext) -> MaintenanceDecision: ...


_KEY_PRESERVING_OPERATORS = frozenset({"BaseScan", "FilteredScan"})


def supports_keyed_refresh(context: MaintenanceContext) -> bool:
    """Whether the change can be applied by keyed refresh: one changed keyed source that has a delta."""
    changed = context.changed_source_ids
    if len(changed) != 1:
        return False
    source_id = next(iter(changed))
    return (
        not context.is_multi_source
        and source_id in (context.source_deltas or {})
        and source_id in context.view.source_keys
        and set(context.operator_names) <= _KEY_PRESERVING_OPERATORS
    )


def select_supported_refresh(context: MaintenanceContext) -> MaintenanceAction:
    """Keyed refresh when it is supported, otherwise full refresh."""
    return MaintenanceAction.KEYED_REFRESH if supports_keyed_refresh(context) else MaintenanceAction.FULL_REFRESH


class LazyMaintenanceSelector:
    """Lazy policy: always ``NOOP``, so a changed view is refreshed only when a query reuses it.

    The maintenance worker then forces a keyed or full refresh of that view before the query reads it.
    """

    def select(self, context: MaintenanceContext) -> MaintenanceDecision:
        if not context.changed_source_ids:
            return MaintenanceDecision(
                action=MaintenanceAction.NOOP,
                reason="all_sources_up_to_date",
            )
        return MaintenanceDecision(
            action=MaintenanceAction.NOOP,
            reason="lazy_defer_until_query_reuse",
        )


class PrototypeDeltaMaintenanceSelector:
    """Eager policy: refresh a view after every change, by keyed refresh when supported, else in full."""

    def select(self, context: MaintenanceContext) -> MaintenanceDecision:
        changed = sorted(context.changed_source_ids)
        if not changed:
            return MaintenanceDecision(
                action=MaintenanceAction.NOOP,
                reason="all_sources_up_to_date",
            )

        if supports_keyed_refresh(context):
            return MaintenanceDecision(
                action=MaintenanceAction.KEYED_REFRESH,
                reason="prototype_single_source_keyed_delta",
            )

        return MaintenanceDecision(
            action=MaintenanceAction.FULL_REFRESH,
            reason="prototype_delta_unsupported_fallback",
        )


class AutoMaintenanceSelector:
    """History-based policy: refresh a view when its maintenance-value score exceeds the threshold.

    The score is computed from the completed workload windows; until the first window has completed, every
    change is maintained.
    """

    def __init__(
        self,
        *,
        half_life_windows: float = 2.0,
        maintenance_threshold_usd: float = 0.0,
    ) -> None:
        if half_life_windows <= 0.0:
            raise ValueError("half_life_windows must be positive.")
        self.half_life_windows = half_life_windows
        self.maintenance_threshold_usd = maintenance_threshold_usd

    def select(self, context: MaintenanceContext) -> MaintenanceDecision:
        changed = sorted(context.changed_source_ids)
        if not changed:
            return MaintenanceDecision(
                action=MaintenanceAction.NOOP,
                reason="all_sources_up_to_date",
            )

        # reuse_history is empty until the first workload window has completed.
        cold_start = not context.reuse_history
        score = None
        if not cold_start:
            score = self.score(context)
            if score.total <= self.maintenance_threshold_usd:
                return MaintenanceDecision(
                    action=MaintenanceAction.NOOP,
                    reason=(
                        f"auto_score_below_threshold:score={score.total:.6f};"
                        f"threshold={self.maintenance_threshold_usd:.6f}"
                    ),
                )

        if not supports_keyed_refresh(context):
            reason = (
                "auto_cold_start_full:completed_windows=0"
                if cold_start
                else f"auto_full_delta_unsupported:score={score.total:.6f}"
            )
            return MaintenanceDecision(
                action=MaintenanceAction.FULL_REFRESH,
                reason=reason,
            )

        reason = (
            "auto_cold_start_keyed:completed_windows=0"
            if cold_start
            else f"auto_keyed_delta:score={score.total:.6f}"
        )
        return MaintenanceDecision(
            action=MaintenanceAction.KEYED_REFRESH,
            reason=reason,
        )

    def score(self, context: MaintenanceContext) -> MaintenanceScore:
        """Predicted reuse saving minus predicted maintenance cost of the view in the next window, in USD."""
        count_score = calculate_maintenance_value_score(
            MaintenanceValueInput(
                reuse_counts=context.reuse_history,
                update_counts=context.update_history,
                half_life_windows=self.half_life_windows,
                reexecution_saving_per_reuse_usd=_unit_samples(
                    context.reuse_saving_history_usd,
                    context.reuse_history,
                ),
                maintenance_cost_per_update_usd=(
                    context.maintenance_cost_per_update_usd
                    or _unit_samples(
                        context.maintenance_cost_history_usd,
                        context.update_history,
                    )
                ),
            )
        )
        return MaintenanceScore(
            total=count_score.score_usd,
            components={
                "predicted_reuse_count": count_score.predicted_reuse_count,
                "predicted_update_count": count_score.predicted_update_count,
                "predicted_saving_usd": count_score.predicted_saving_usd,
                "predicted_maintenance_cost_usd": count_score.predicted_maintenance_cost_usd,
            },
        )


def _unit_samples(
    window_totals: tuple[float, ...],
    event_counts: tuple[int, ...],
) -> tuple[float, ...]:
    """Mean value per event over all windows as a one-sample tuple; empty when there were no events."""
    event_count = sum(event_counts)
    return (sum(window_totals) / event_count,) if event_count else ()
