"""Entry point of SemMV: register tables, create views, run queries and apply mutations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
from typing import Any

from pydantic import BaseModel

from palimpzest.core.data.datamanager import TableDataManager
from palimpzest.core.data.datamanager.datamanager import DataManager
from palimpzest.core.data.dataset import Dataset
from palimpzest.query.processor.config import QueryProcessorConfig
from palimpzest.semmv.mv.maintenance import MaintenanceSelector
from palimpzest.semmv.mv.maintenance_metrics import (
    BackgroundMaintenanceMetric,
    BackgroundMaintenanceSummary,
    MaintenanceExperimentSummary,
)
from palimpzest.semmv.mv.maintenance_worker import (
    BackgroundMaintenanceOutcome,
    MaintenanceTimingMode,
    MaintenanceWorker,
)
from palimpzest.semmv.mv.mv_manager import MVManager
from palimpzest.semmv.mv.mv_storage import MaterializedViewMetadata, MVStorageEngine
from palimpzest.semmv.mv.query_store import QueryStore


class MaterializedViewPipeline:
    """Own the view storage, the view manager, the source tables and the background maintenance worker.

    Mutations enqueue maintenance and return; a query that reuses a stale view waits until it is refreshed.
    """

    def __init__(
        self,
        state_dir: str | Path,
        *,
        selector: MaintenanceSelector | None = None,
        query_config: QueryProcessorConfig | None = None,
        report_maintenance: bool = False,
        workload_history_windows: int = 5,
        workload_window_size: int = 2,
        maintenance_scheduling_delay_secs: float = 0.01,
        maintenance_batching_latency_multiplier: float = 1.0,
        maintenance_max_batching_delay_secs: float = 2.0,
        maintenance_timing_mode: MaintenanceTimingMode = MaintenanceTimingMode.ADAPTIVE,
    ) -> None:
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.storage = MVStorageEngine(self.state_dir / "views.sqlite3")
        self.query_store = QueryStore(self.state_dir / "queries")
        self.manager = MVManager(
            query_store=self.query_store,
            storage=self.storage,
            selector=selector,
            query_config=query_config,
            report_maintenance=report_maintenance,
            workload_history_windows=workload_history_windows,
            workload_window_size=workload_window_size,
        )
        self.maintenance_worker = MaintenanceWorker(
            self.manager,
            scheduling_delay_secs=maintenance_scheduling_delay_secs,
            batching_latency_multiplier=maintenance_batching_latency_multiplier,
            max_batching_delay_secs=maintenance_max_batching_delay_secs,
            timing_mode=maintenance_timing_mode,
        )
        self._sources: dict[str, DataManager] = {}
        self._closed = False
        self._experiment_lock = Lock()
        self._experiment_started_at = perf_counter()
        self._experiment_query_count = 0
        self._experiment_query_latency_secs = 0.0
        self._experiment_mutation_count = 0
        self._experiment_mutation_latency_secs = 0.0
        self._mutation_batch_depth = 0
        # Start of the measured interval: index into the maintenance history, and monotonic time.
        self._history_offset = 0
        self._experiment_started_monotonic = monotonic()

    @property
    def maintenance_metrics(self) -> tuple[BackgroundMaintenanceMetric, ...]:
        """The recorded maintenance batches."""
        return self.maintenance_worker.metrics.records()

    @property
    def maintenance_metrics_summary(self) -> BackgroundMaintenanceSummary:
        """Aggregates over the recorded maintenance batches."""
        return self.maintenance_worker.metrics.summary()

    @property
    def maintenance_experiment_summary(self) -> MaintenanceExperimentSummary:
        """Cost and latency of queries, mutations and maintenance in the measured interval."""
        background = self.maintenance_metrics_summary
        usage = self.manager.maintenance_usage_summary()
        blocked = self.manager.view_access_coordinator.query_block_stats()
        with self._experiment_lock:
            workload_wall_latency = perf_counter() - self._experiment_started_at
            query_count = self._experiment_query_count
            query_latency = self._experiment_query_latency_secs
            mutation_count = self._experiment_mutation_count
            mutation_latency = self._experiment_mutation_latency_secs
        return MaintenanceExperimentSummary(
            workload_wall_latency_secs=workload_wall_latency,
            query_count=query_count,
            total_query_latency_secs=query_latency,
            mutation_count=mutation_count,
            total_mutation_latency_secs=mutation_latency,
            maintenance_count=background.refreshed_view_count,
            proactive_maintenance_count=background.proactive_maintenance_count,
            reuse_triggered_maintenance_count=background.reuse_triggered_maintenance_count,
            maintenance_latency_secs=background.total_execution_latency_secs,
            proactive_maintenance_latency_secs=background.proactive_execution_latency_secs,
            reuse_triggered_execution_latency_secs=background.reuse_triggered_execution_latency_secs,
            reuse_triggered_maintenance_latency_secs=background.total_query_wait_latency_secs,
            query_blocked_count=blocked.blocked_acquisitions,
            query_blocked_latency_secs=blocked.blocked_secs,
            maintenance_cost_usd=background.total_cost_usd,
            proactive_maintenance_cost_usd=background.proactive_cost_usd,
            reuse_triggered_maintenance_cost_usd=background.reuse_triggered_cost_usd,
            unused_maintenance_count=usage["unused_refresh_count"],
            proactive_evaluated_rows=usage["proactive_evaluated_rows"],
            used_maintenance_rows=usage["used_rows"],
            overwritten_maintenance_rows=usage["overwritten_rows"],
            never_used_maintenance_rows=usage["never_used_rows"],
            wasted_maintenance_cost_usd=usage["wasted_cost_usd"],
        )

    def maintenance_events(self) -> list[dict[str, Any]]:
        """One record per view maintenance of the measured interval that ran the filter.

        Times are seconds since the interval started; ``staleness_secs`` runs from the oldest covered update
        to completion, and ``io_latency_secs`` is the latency not spent in the filter.
        """
        origin = self._experiment_started_monotonic
        events = []
        for result in self.manager.maintenance_history[self._history_offset:]:
            # Skip update-time decisions and maintenance that evaluated no row.
            if result.phase != "execution" or result.rows_written == 0:
                continue
            pending = result.pending_since
            events.append({
                "view_id": result.view.view_id,
                "view_name": result.view.view_name,
                "refreshed": result.refreshed,
                "action": result.action.value,
                "reason": result.reason,
                "query_caused": result.triggered_by_reuse,
                "updates_covered": result.updates_covered,
                "rows_evaluated": result.rows_written,
                "inserted_rows": result.inserted_rows,
                "relevant_updated_rows": result.relevant_updated_rows,
                "content_only_updated_rows": result.content_only_updated_rows,
                "deleted_rows": result.deleted_rows,
                "cost_usd": result.cost_usd,
                "latency_secs": result.latency_secs,
                "evaluation_latency_secs": result.evaluation_latency_secs,
                "io_latency_secs": max(0.0, result.latency_secs - result.evaluation_latency_secs),
                "t_pending": None if pending is None else pending - origin,
                "t_started": result.started_at - origin,
                "t_completed": result.completed_at - origin,
                "start_delay_secs": None if pending is None else max(0.0, result.started_at - pending),
                "staleness_secs": None if pending is None else max(0.0, result.completed_at - pending),
            })
        return events

    def maintenance_decisions(self) -> list[dict[str, Any]]:
        """The maintain-or-defer decisions of the measured interval; ``t`` is seconds since it started."""
        origin = self._experiment_started_monotonic
        return [
            {**{key: value for key, value in entry.items() if key != "at"}, "t": entry["at"] - origin}
            for entry in list(self.manager.maintenance_decisions)
        ]

    def maintenance_detail_summary(self) -> dict[str, Any]:
        """Aggregates of ``maintenance_events`` and ``maintenance_decisions``, and counts of reads of stale views."""
        events = [event for event in self.maintenance_events() if event["refreshed"]]
        decisions = self.maintenance_decisions()
        reads = self.manager.view_access_coordinator.query_block_stats()

        def mean(values):
            values = [value for value in values if value is not None]
            return sum(values) / len(values) if values else 0.0

        def peak(values):
            values = [value for value in values if value is not None]
            return max(values) if values else 0.0

        proactive = [event for event in events if not event["query_caused"]]
        query_caused = [event for event in events if event["query_caused"]]
        updates_covered = sum(event["updates_covered"] for event in events)
        return {
            "refresh_count": len(events),
            "keyed_refresh_count": sum(event["action"] == "keyed_refresh" for event in events),
            "full_refresh_count": sum(event["action"] == "full_refresh" for event in events),
            "proactive_refresh_count": len(proactive),
            "query_caused_refresh_count": len(query_caused),
            # Rows the refreshes evaluated, by kind of change.
            "rows_evaluated": sum(event["rows_evaluated"] for event in events),
            "inserted_rows": sum(event["inserted_rows"] for event in events),
            "relevant_updated_rows": sum(event["relevant_updated_rows"] for event in events),
            "deleted_rows": sum(event["deleted_rows"] for event in events),
            # Maintenance time.
            "latency_secs": sum(event["latency_secs"] for event in events),
            "evaluation_latency_secs": sum(event["evaluation_latency_secs"] for event in events),
            "io_latency_secs": sum(event["io_latency_secs"] for event in events),
            # How long views stayed stale before a refresh completed.
            "mean_staleness_secs": mean(event["staleness_secs"] for event in events),
            "max_staleness_secs": peak(event["staleness_secs"] for event in events),
            "proactive_mean_staleness_secs": mean(event["staleness_secs"] for event in proactive),
            "query_caused_mean_staleness_secs": mean(event["staleness_secs"] for event in query_caused),
            "mean_start_delay_secs": mean(event["start_delay_secs"] for event in events),
            # Source updates covered by each refresh.
            "updates_covered": updates_covered,
            "updates_per_refresh": updates_covered / len(events) if events else 0.0,
            # Maintain-or-defer decisions.
            "decision_count": len(decisions),
            "maintain_decision_count": sum(entry["maintain"] for entry in decisions),
            "defer_decision_count": sum(not entry["maintain"] for entry in decisions),
            "failed_decision_count": sum(entry["reason"].startswith("decision_failed") for entry in decisions),
            "decision_latency_secs": sum(entry["decision_latency_secs"] for entry in decisions),
            # Reads of reused views, and those that found an update not yet maintained.
            "mv_read_count": reads.read_acquisitions,
            "stale_mv_read_count": reads.stale_read_acquisitions,
            "stale_mv_read_fraction": (
                reads.stale_read_acquisitions / reads.read_acquisitions if reads.read_acquisitions else 0.0
            ),
        }

    def reset_maintenance_experiment_metrics(self) -> None:
        """Start a new measured interval: clear all maintenance, query and mutation metrics."""
        self.maintenance_worker.metrics.clear()
        self.manager.reset_maintenance_usage_metrics()
        self.manager.view_access_coordinator.reset_query_block_stats()
        self.manager.unselected_reuse_candidates.clear()
        self.manager.maintenance_decisions.clear()
        self._history_offset = len(self.manager.maintenance_history)
        self._experiment_started_monotonic = monotonic()
        with self._experiment_lock:
            self._experiment_started_at = perf_counter()
            self._experiment_query_count = 0
            self._experiment_query_latency_secs = 0.0
            self._experiment_mutation_count = 0
            self._experiment_mutation_latency_secs = 0.0

    def add_table(
        self,
        *,
        source_id: str,
        file_path: str | Path,
        source_key: str,
        schema: type[BaseModel] | list[dict] | None = None,
    ) -> TableDataManager:
        """Create a source table backed by a CSV file and register it for maintenance."""
        self._ensure_open()
        if source_id in self._sources:
            raise ValueError(f"Source {source_id!r} is already registered.")
        table = TableDataManager(
            id=source_id,
            file_path=file_path,
            schema=schema,
            mv_engine=self.maintenance_worker,
            source_key=source_key,
        )
        self._sources[source_id] = table
        return table

    def source(self, source_id: str) -> Dataset:
        """Return the current contents of a source as the root ``Dataset`` of a query."""
        return self._get_source(source_id).get_data()

    def create_view(
        self,
        query: Dataset,
        *,
        name: str,
        decisions: Mapping[str, bool] | None = None,
    ) -> MaterializedViewMetadata:
        """Materialize a ``Source -> Filter`` query as an annotated view.

        The view stores every source row with its filter decision. ``decisions`` (source key -> decision for
        every current row) are stored as given instead of executing the filter.
        """
        self._ensure_open()
        return self.manager.create_view(query, name=name, decisions=decisions)

    def run_query(
        self,
        query: Dataset,
        *,
        config: QueryProcessorConfig | None = None,
    ):
        """Run a Palimpzest query (with the manager's config unless ``config`` is given) and record its latency."""
        self._ensure_open()
        started_at = perf_counter()
        result = query.run(config or self.manager.query_config)
        with self._experiment_lock:
            self._experiment_query_count += 1
            self._experiment_query_latency_secs += perf_counter() - started_at
        return result

    def flush_maintenance(
        self,
        *,
        timeout: float | None = None,
        raise_errors: bool = True,
        include_deferred: bool = False,
    ) -> tuple[BackgroundMaintenanceOutcome, ...]:
        """Wait for runnable maintenance and return its outcomes; ``include_deferred`` also forces deferred work."""
        self._ensure_open()
        outcomes = self.maintenance_worker.flush(
            timeout=timeout,
            include_deferred=include_deferred,
        )
        if raise_errors:
            self.maintenance_worker.raise_errors()
        return outcomes

    @contextmanager
    def mutation_batch(self) -> Iterator[None]:
        """Treat every mutation in this block as one logical write.

        Each changed source sends a single maintenance notification when the block exits, and the block
        counts as one mutation in the metrics.
        """
        self._ensure_open()
        started_at = perf_counter()
        self._mutation_batch_depth += 1
        try:
            with ExitStack() as stack:
                for source in self._sources.values():
                    stack.enter_context(source.batch_changes())
                yield
        finally:
            self._mutation_batch_depth -= 1
            if self._mutation_batch_depth == 0:
                self._record_mutation_latency(started_at, force=True)

    def insert(self, source_id: str, *, records: Any) -> int:
        """Insert rows and enqueue maintenance; return the number of rows changed."""
        self._ensure_open()
        started_at = perf_counter()
        changed = self._get_source(source_id).insert(records=records)
        self._record_mutation_latency(started_at)
        return changed

    def update(self, source_id: str, *, where: dict[str, Any], values: dict[str, Any]) -> int:
        """Update rows and enqueue maintenance; return the number of rows changed."""
        self._ensure_open()
        started_at = perf_counter()
        changed = self._get_source(source_id).update(where=where, values=values)
        self._record_mutation_latency(started_at)
        return changed

    def delete(self, source_id: str, *, where: dict[str, Any]) -> int:
        """Delete rows and enqueue maintenance; return the number of rows changed."""
        self._ensure_open()
        started_at = perf_counter()
        changed = self._get_source(source_id).delete(where=where)
        self._record_mutation_latency(started_at)
        return changed

    def _record_mutation_latency(self, started_at: float, *, force: bool = False) -> None:
        if self._mutation_batch_depth and not force:
            return  # counted once by the enclosing mutation_batch()
        with self._experiment_lock:
            self._experiment_mutation_count += 1
            self._experiment_mutation_latency_secs += perf_counter() - started_at

    def close(self) -> None:
        """Stop the maintenance worker and raise its first error, if any. Repeated calls are harmless."""
        if self._closed:
            return
        self.maintenance_worker.shutdown(wait=True)
        self.maintenance_worker.raise_errors()
        self._closed = True

    def __enter__(self) -> MaterializedViewPipeline:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _get_source(self, source_id: str) -> DataManager:
        self._ensure_open()
        try:
            return self._sources[source_id]
        except KeyError as exc:
            raise KeyError(f"Unknown source: {source_id!r}.") from exc

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MaterializedViewPipeline is closed.")
