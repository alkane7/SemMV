"""Reuse history: the reuses the optimizer selected, stored per workload window for the maintenance policy."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any

from palimpzest.semmv.mv.mv_storage import MVStorageEngine

if TYPE_CHECKING:
    from palimpzest.semmv.cost.costmodel import ReuseCostEstimate


@dataclass(frozen=True)
class AppliedReuseRecord:
    """One stored reuse of a view: the estimated cost of the query without and with the view."""

    event_id: int
    view_id: str
    window_id: int
    reexecution_cost_usd: float
    reuse_cost_usd: float
    query_execution_id: str | None = None
    relation: str | None = None
    strategy: str | None = None


class ReuseHistoryManager:
    """Store each reuse the optimizer selected in the current workload window, and track that window's ID.

    Only reuses of the selected plan may be recorded.
    """

    def __init__(
        self,
        storage: MVStorageEngine,
        *,
        history_windows: int = 5,
        initial_window_id: int = 0,
    ) -> None:
        if history_windows < 1:
            raise ValueError("history_windows must be positive.")
        if initial_window_id < 0:
            raise ValueError("initial_window_id must be non-negative.")
        self.storage = storage
        self.history_windows = history_windows
        self._window_id = initial_window_id

    @property
    def current_window_id(self) -> int:
        return self._window_id

    def advance_window(self) -> int:
        """Close the current workload window and return the ID of the next one."""
        self._window_id += 1
        return self._window_id

    def record_applied_reuse(
        self,
        view_id: str,
        reexecution_cost_usd: float,
        reuse_cost_usd: float,
        *,
        query_execution_id: str | None = None,
        relation: str | None = None,
        strategy: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AppliedReuseRecord:
        """Store one reuse of a view with the query's cost without and with the view (finite, non-negative)."""
        costs = (reexecution_cost_usd, reuse_cost_usd)
        if any(
            not isinstance(value, (int, float)) or not isfinite(value) or value < 0.0
            for value in costs
        ):
            raise ValueError("execution costs must be finite and non-negative.")
        event_id = self.storage.record_reuse_event(
            view_id,
            window_id=self._window_id,
            reexecution_cost_usd=float(reexecution_cost_usd),
            reuse_cost_usd=float(reuse_cost_usd),
            query_execution_id=query_execution_id,
            relation=relation,
            strategy=strategy,
            metadata=metadata,
        )
        return AppliedReuseRecord(
            event_id=event_id,
            view_id=view_id,
            window_id=self._window_id,
            reexecution_cost_usd=float(reexecution_cost_usd),
            reuse_cost_usd=float(reuse_cost_usd),
            query_execution_id=query_execution_id,
            relation=relation,
            strategy=strategy,
        )

    def record_applied_rewrite(
        self,
        view_id: str,
        estimate: ReuseCostEstimate,
        *,
        query_execution_id: str | None = None,
        relation: str | None = None,
        strategy: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AppliedReuseRecord:
        """Store one reuse of a view from the optimizer's cost estimate of the selected rewrite."""
        return self.record_applied_reuse(
            view_id,
            estimate.reexecution_cost_usd,
            estimate.reuse_cost_usd,
            query_execution_id=query_execution_id,
            relation=relation,
            strategy=strategy,
            metadata=metadata,
        )

