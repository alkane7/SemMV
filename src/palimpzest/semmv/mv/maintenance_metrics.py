"""In-memory metrics of background materialized-view maintenance."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class BackgroundMaintenanceMetric:
    """One maintenance batch executed by the background worker for one source.

    ``update_count`` counts each source mutation in one batch only, so it can be zero.
    ``queue_latency_secs`` runs from the oldest coalesced notification to the start of execution, and
    ``execution_latency_secs`` is the duration of the ``MVManager.maintain_source`` call.
    """

    batch_id: str
    source_id: str
    view_ids: tuple[str, ...]
    update_count: int
    queue_latency_secs: float
    execution_latency_secs: float
    query_wait_latency_secs: float
    maintenance_cost_usd: float
    refreshed_view_count: int
    priority_requested: bool
    trigger: str
    succeeded: bool
    error_type: str | None = None


@dataclass(frozen=True)
class BackgroundMaintenanceSummary:
    """Aggregates over the recorded batches; "reuse-triggered" batches were caused by a waiting query."""

    batch_count: int
    update_count: int
    coalesced_update_count: int
    refreshed_view_count: int
    failed_batch_count: int
    priority_batch_count: int
    proactive_maintenance_count: int
    reuse_triggered_maintenance_count: int
    total_cost_usd: float
    proactive_cost_usd: float
    reuse_triggered_cost_usd: float
    total_execution_latency_secs: float
    proactive_execution_latency_secs: float
    reuse_triggered_execution_latency_secs: float
    total_queue_latency_secs: float
    total_query_wait_latency_secs: float
    average_execution_latency_secs: float
    average_queue_latency_secs: float


@dataclass(frozen=True)
class MaintenanceExperimentSummary:
    """Cost and latency of queries, mutations and maintenance over one measured interval.

    Maintenance counts are refreshed views. Reuse-triggered maintenance was caused by a query waiting for
    a stale view, and everything else is proactive. ``reuse_triggered_maintenance_latency_secs`` runs from
    the query's request to the end of its refresh; ``query_blocked_latency_secs`` is the total time queries
    waited for maintenance of any kind.
    """

    workload_wall_latency_secs: float
    query_count: int
    total_query_latency_secs: float
    mutation_count: int
    total_mutation_latency_secs: float
    maintenance_count: int
    proactive_maintenance_count: int
    reuse_triggered_maintenance_count: int
    maintenance_latency_secs: float
    proactive_maintenance_latency_secs: float
    reuse_triggered_execution_latency_secs: float
    reuse_triggered_maintenance_latency_secs: float
    query_blocked_count: int
    query_blocked_latency_secs: float
    maintenance_cost_usd: float
    proactive_maintenance_cost_usd: float
    reuse_triggered_maintenance_cost_usd: float
    unused_maintenance_count: int
    # Rows evaluated by proactive maintenance, and whether a query used them.
    proactive_evaluated_rows: int = 0
    used_maintenance_rows: int = 0
    overwritten_maintenance_rows: int = 0
    never_used_maintenance_rows: int = 0
    wasted_maintenance_cost_usd: float = 0.0


class BackgroundMaintenanceMetrics:
    """Thread-safe collector of ``BackgroundMaintenanceMetric`` records."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._records: list[BackgroundMaintenanceMetric] = []

    def record(self, metric: BackgroundMaintenanceMetric) -> None:
        with self._lock:
            self._records.append(metric)

    def records(self) -> tuple[BackgroundMaintenanceMetric, ...]:
        with self._lock:
            return tuple(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def summary(self) -> BackgroundMaintenanceSummary:
        records = self.records()
        batch_count = len(records)
        total_execution_latency = sum(record.execution_latency_secs for record in records)
        total_queue_latency = sum(record.queue_latency_secs for record in records)
        update_count = sum(record.update_count for record in records)
        proactive_records = tuple(record for record in records if not record.priority_requested)
        reuse_triggered_records = tuple(record for record in records if record.priority_requested)
        return BackgroundMaintenanceSummary(
            batch_count=batch_count,
            update_count=update_count,
            # Updates beyond the first of each batch; a batch may carry no update.
            coalesced_update_count=sum(
                max(record.update_count - 1, 0) for record in records
            ),
            refreshed_view_count=sum(record.refreshed_view_count for record in records),
            failed_batch_count=sum(not record.succeeded for record in records),
            priority_batch_count=sum(record.priority_requested for record in records),
            proactive_maintenance_count=sum(
                record.refreshed_view_count for record in proactive_records
            ),
            reuse_triggered_maintenance_count=sum(
                record.refreshed_view_count for record in reuse_triggered_records
            ),
            total_cost_usd=sum(record.maintenance_cost_usd for record in records),
            proactive_cost_usd=sum(record.maintenance_cost_usd for record in proactive_records),
            reuse_triggered_cost_usd=sum(
                record.maintenance_cost_usd for record in reuse_triggered_records
            ),
            total_execution_latency_secs=total_execution_latency,
            proactive_execution_latency_secs=sum(
                record.execution_latency_secs for record in proactive_records
            ),
            reuse_triggered_execution_latency_secs=sum(
                record.execution_latency_secs for record in reuse_triggered_records
            ),
            total_queue_latency_secs=total_queue_latency,
            total_query_wait_latency_secs=sum(
                record.query_wait_latency_secs for record in reuse_triggered_records
            ),
            average_execution_latency_secs=(total_execution_latency / batch_count if batch_count else 0.0),
            average_queue_latency_secs=(total_queue_latency / batch_count if batch_count else 0.0),
        )
