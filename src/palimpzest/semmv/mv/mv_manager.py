"""Coordinate runtime maintenance of stored materialized views."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from threading import Lock, RLock
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Any


from palimpzest.core.data.datamanager.datamanager import DataManager, SourceChange
from palimpzest.core.data.dataset import Dataset
from palimpzest.core.data.iter_dataset import MemoryDataset
from palimpzest.query.processor.config import ExecutionOrigin, QueryProcessorConfig
from palimpzest.semmv.models import DatasetDelta
from palimpzest.semmv.mv.maintenance import (
    MaintenanceAction,
    MaintenanceContext,
    MaintenanceDecision,
    MaintenanceSelector,
    PrototypeDeltaMaintenanceSelector,
    select_supported_refresh,
)
from palimpzest.semmv.mv.mv_storage import MaterializedViewMetadata, MVStorageEngine
from palimpzest.semmv.mv.mv_storage.models import ANNOTATED_MATERIALIZATION
from palimpzest.semmv.mv.query_store import QueryStore, StoredQuery
from palimpzest.semmv.mv.reuse_history import AppliedReuseRecord, ReuseHistoryManager
from palimpzest.semmv.mv.view_access import ViewAccessCoordinator
from palimpzest.semmv.source import SourceSnapshot, diff_source_snapshots, load_source_snapshot
from palimpzest.semmv.versioning import compute_row_hash
from palimpzest.utils.hash_helpers import hash_for_id

if TYPE_CHECKING:
    from palimpzest.semmv.cost.costmodel import ReuseCostEstimate
    from palimpzest.semmv.reuse.types import AnnotatedSource

DEFAULT_DECISION_FIELD = "semmv_decision"


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViewMaintenanceResult:
    """Outcome of selecting and executing maintenance for one view."""

    refreshed: bool
    view: MaterializedViewMetadata
    previous_source_versions: dict[str, str]
    current_source_versions: dict[str, str]
    rows_written: int = 0
    reason: str = "refreshed"
    action: MaintenanceAction = MaintenanceAction.FULL_REFRESH
    cost_usd: float = 0.0
    latency_secs: float = 0.0
    updates_covered: int = 0
    triggered_by_reuse: bool = False
    # "execution": maintenance ran; "update_decision": the policy deferred the view at update time.
    phase: str = "execution"
    # Row counts of the refresh delta; a full refresh reports every row as inserted.
    inserted_rows: int = 0
    relevant_updated_rows: int = 0
    content_only_updated_rows: int = 0
    deleted_rows: int = 0
    # Part of latency_secs spent running the filter on the evaluated rows.
    evaluation_latency_secs: float = 0.0
    # time.monotonic() timestamps; pending_since is the oldest unmaintained update this result covers.
    pending_since: float | None = None
    started_at: float = 0.0
    completed_at: float = 0.0


@dataclass(frozen=True)
class RefreshEstimate:
    """Planning-time estimate of the refresh a stale view needs before reuse.

    ``cost_usd`` is the cost charged to plan selection: 0 when background maintenance has already ``scheduled``
    the refresh, otherwise ``maintenance_cost_usd``, the estimated cost of the refresh itself.
    """

    source_id: str
    source_version: str
    action: MaintenanceAction
    rows: int
    cost_usd: float
    time_secs: float
    maintenance_cost_usd: float = 0.0
    scheduled: bool = False


@dataclass(frozen=True)
class _RegisteredSource:
    manager: DataManager


class MVManager:
    """Coordinate view creation, view maintenance and the workload statistics."""

    def __init__(
        self,
        *,
        query_store: QueryStore,
        storage: MVStorageEngine,
        selector: MaintenanceSelector | None = None,
        query_config: QueryProcessorConfig | None = None,
        report_maintenance: bool = False,
        workload_history_windows: int = 5,
        workload_window_size: int = 2,
    ) -> None:
        if workload_history_windows < 1:
            raise ValueError("workload_history_windows must be positive.")
        if not isinstance(workload_window_size, int) or isinstance(workload_window_size, bool):
            raise ValueError("workload_window_size must be a positive integer.")
        if workload_window_size < 1:
            raise ValueError("workload_window_size must be a positive integer.")
        self.query_store = query_store
        self.storage = storage
        # The default selector uses a keyed refresh where supported and a full refresh otherwise.
        self.selector = selector or PrototypeDeltaMaintenanceSelector()
        self.query_config = query_config
        self.report_maintenance = report_maintenance
        self.workload_history_windows = workload_history_windows
        self.workload_window_size = workload_window_size
        self.reuse_history = ReuseHistoryManager(
            storage,
            history_windows=workload_history_windows,
        )
        self.view_access_coordinator = ViewAccessCoordinator()
        self.maintenance_history: list[ViewMaintenanceResult] = []
        # Update-time policy decisions, one entry per (update, view).
        self.maintenance_decisions: list[dict[str, Any]] = []
        # Validated candidates that lost plan selection; kept apart from the reuse history.
        self.unselected_reuse_candidates: list[dict[str, Any]] = []
        self._maintenance_usage_lock = Lock()
        # Rows evaluated by proactive refreshes and not yet reused (view_id -> key -> refresh id), and per-refresh counters.
        self._pending_refreshed_rows: dict[str, dict[str, int]] = {}
        self._refresh_usage: dict[int, dict[str, float]] = {}
        self._queries_in_current_window = 0
        self._workload_window_lock = Lock()
        # Views with a maintain decision whose refresh has not executed yet; guarded by _maintenance_count_lock.
        self._decided_unexecuted_views: set[str] = set()
        self._maintenance_count_lock = RLock()
        self._sources: dict[str, _RegisteredSource] = {}
        # view_id -> whether background maintenance has a refresh of the view queued or running.
        self._scheduled_refresh_probe: Callable[[str], bool] | None = None
        self._view_source_snapshots: dict[tuple[str, str], SourceSnapshot] = {}

    def set_scheduled_refresh_probe(self, probe: Callable[[str], bool] | None) -> None:
        """Let the maintenance worker report which views already have a refresh queued."""
        self._scheduled_refresh_probe = probe

    def register_source(self, source: DataManager) -> None:
        """Register a source table, which must have a ``source_key``, so that its views can be maintained."""
        if source.source_key is None:
            raise ValueError(f"Source {source.id!r} has no source_key; configure it on the DataManager.")
        self._sources[source.id] = _RegisteredSource(source)

    def create_view(
        self,
        query: Dataset,
        *,
        name: str,
        source_versions: Mapping[str, str] | None = None,
        source_key: str | None = None,
        decision_field: str = DEFAULT_DECISION_FIELD,
        decisions: Mapping[str, bool] | None = None,
    ) -> MaterializedViewMetadata:
        """Record a ``Source -> Filter`` query and store it as an annotated view.

        The view stores every row of its single keyed source, in source order, with a Boolean ``decision_field``
        that is True exactly when the filter keeps the row. ``decisions`` (source key -> decision for every
        current row), when given, are stored instead of executing the filter.
        """
        if not name.strip():
            raise ValueError("name must be non-empty.")
        if not isinstance(decision_field, str) or not decision_field.strip():
            raise ValueError("decision_field must be a non-empty string.")

        described_query = self.query_store.describe(query)
        versions = self._resolve_source_versions(
            query,
            described_query.source_ids,
            source_versions=source_versions,
            source_key=source_key,
        )
        source_keys = self._resolve_source_keys(described_query.source_ids, source_key=source_key)
        self._validate_annotated_definition(described_query, source_keys)
        # Rows, version and refresh baseline all come from the query's in-memory root, so they describe one table state.
        (source_id, key_field), = source_keys.items()
        root_snapshot = load_source_snapshot(query, key_field)
        if source_versions is None:
            versions = {source_id: root_snapshot.source_version}
        view_id = hash_for_id(f"{described_query.query_fingerprint}:annotated:{decision_field}")
        existing = self.storage.get_view(view_id)
        if existing is not None:
            if existing.view_name != name:
                raise ValueError(
                    f"This query already has a view with a different name; view_name={existing.view_name!r}."
                )
            return existing

        stored_query = self.query_store.record(query, query_id=view_id)
        header = MaterializedViewMetadata(
            view_id=view_id,
            query_id=view_id,
            view_name=name,
            source_versions=versions,
            source_keys=source_keys,
            output_schema_fingerprint=stored_query.output_schema_fingerprint,
            materialization=ANNOTATED_MATERIALIZATION,
            decision_field=decision_field,
            filter_node_id=stored_query.output_node_id,
        )
        stored_view = self.storage.save_annotated_view(
            header,
            query,
            source_rows=_root_rows(query),
            query_config=self._query_config_for_origin(ExecutionOrigin.MV_CREATION),
            decisions=decisions,
        )
        self._view_source_snapshots[(view_id, source_id)] = root_snapshot
        return stored_view

    @staticmethod
    def _validate_annotated_definition(described_query, source_keys: Mapping[str, str]) -> None:
        """Enforce the annotated shape: one filter reading one keyed source."""
        nodes = described_query.nodes
        output = described_query.get_node(described_query.output_node_id)
        if len(nodes) != 2 or len(output.input_node_ids) != 1 or output.operator_name != "FilteredScan":
            raise ValueError(
                "Annotated views require a Source -> Filter query; "
                f"got operators {described_query.operator_names}."
            )
        root = described_query.get_node(output.input_node_ids[0])
        if root.input_node_ids:
            raise ValueError("The filter of an annotated view must read the source directly.")
        if len(described_query.source_ids) != 1 or len(source_keys) != 1:
            raise ValueError("Annotated views require one registered source with a source_key.")

    def describe_materialization(self, header: MaterializedViewMetadata) -> AnnotatedSource | None:
        """Return the filter node and decision field of an annotated view, for the optimizer."""
        if not header.is_annotated:
            return None
        from palimpzest.semmv.reuse.types import AnnotatedSource

        return AnnotatedSource(
            filter_node_id=header.filter_node_id,
            decision_field=header.decision_field,
        )

    def maintain_view(
        self,
        view_id: str,
        *,
        sources: Mapping[str, Dataset],
        source_versions: Mapping[str, str],
        source_deltas: Mapping[str, DatasetDelta] | None = None,
        force_refresh: bool = False,
        decided: bool = False,
        updates_covered: int = 1,
        pending_since: float | None = None,
    ) -> ViewMaintenanceResult:
        """Select and execute maintenance for one materialized view.

        ``force_refresh`` (a query has selected this stale view) and ``decided`` (the policy chose to maintain the
        view when the update arrived) both turn a policy ``NOOP`` on a changed source into a refresh.
        """
        if (
            not isinstance(updates_covered, int)
            or isinstance(updates_covered, bool)
            or updates_covered < 1
        ):
            raise ValueError("updates_covered must be a positive integer.")
        with self.view_access_coordinator.maintenance_access(view_id):
            return self._maintain_view_exclusively(
                view_id,
                sources=sources,
                source_versions=source_versions,
                source_deltas=source_deltas,
                force_refresh=force_refresh,
                decided=decided,
                updates_covered=updates_covered,
                pending_since=pending_since,
            )

    def _maintain_view_exclusively(
        self,
        view_id: str,
        *,
        sources: Mapping[str, Dataset],
        source_versions: Mapping[str, str],
        source_deltas: Mapping[str, DatasetDelta] | None = None,
        force_refresh: bool = False,
        decided: bool = False,
        updates_covered: int = 1,
        pending_since: float | None = None,
    ) -> ViewMaintenanceResult:
        """Run selection and maintenance while the caller holds write access."""
        maintenance_start = perf_counter()
        started_at = monotonic()
        view = self._get_view(view_id)
        versions = dict(source_versions)
        self._validate_source_versions(view, versions)
        stored_query = self.query_store.load(view.query_id)
        context = self._build_maintenance_context(
            view,
            stored_query,
            current_source_versions=versions,
            source_deltas=dict(source_deltas) if source_deltas is not None else None,
        )
        decision = self.selector.select(context)
        if not isinstance(decision, MaintenanceDecision):
            raise TypeError("Maintenance selector must return MaintenanceDecision.")

        if (
            (force_refresh or decided)
            and decision.action is MaintenanceAction.NOOP
            and context.changed_source_ids
        ):
            # A query needs current rows, or the policy already decided to maintain: refresh anyway.
            fallback_action = select_supported_refresh(context)
            origin = "query_reuse_forced_refresh" if force_refresh else "decided_at_update"
            decision = MaintenanceDecision(
                action=fallback_action,
                reason=f"{origin}:{fallback_action.value}",
            )

        if decision.action is MaintenanceAction.NOOP:
            return self._record_maintenance_result(
                ViewMaintenanceResult(
                    refreshed=False,
                    view=view,
                    previous_source_versions=view.source_versions,
                    current_source_versions=versions,
                    reason=decision.reason,
                    action=decision.action,
                    latency_secs=perf_counter() - maintenance_start,
                    pending_since=pending_since,
                    started_at=started_at,
                    completed_at=monotonic(),
                )
            )
        (
            updated, rows_evaluated, execution_cost, evaluated_keys, overwritten_keys, details,
        ) = self._refresh_annotated(
            view,
            decision.action,
            context=context,
            sources=sources,
            source_versions=versions,
            source_deltas=source_deltas,
        )
        self._account_refresh_usage(
            view.view_id,
            evaluated_keys=evaluated_keys,
            overwritten_keys=overwritten_keys,
            cost_usd=execution_cost,
            proactive=not force_refresh,
        )
        return self._record_maintenance_result(
            ViewMaintenanceResult(
                refreshed=True,
                view=updated,
                previous_source_versions=view.source_versions,
                current_source_versions=versions,
                rows_written=rows_evaluated,
                reason=decision.reason,
                action=decision.action,
                cost_usd=execution_cost,
                latency_secs=perf_counter() - maintenance_start,
                updates_covered=updates_covered,
                triggered_by_reuse=force_refresh,
                pending_since=pending_since,
                started_at=started_at,
                completed_at=monotonic(),
                **details,
            )
        )

    def _refresh_annotated(
        self,
        view: MaterializedViewMetadata,
        action: MaintenanceAction,
        *,
        context: MaintenanceContext,
        sources: Mapping[str, Dataset],
        source_versions: Mapping[str, str],
        source_deltas: Mapping[str, DatasetDelta] | None,
    ) -> tuple[MaterializedViewMetadata, int, float, list[str], list[str] | None, dict[str, Any]]:
        """Refresh an annotated view so that it covers the current table.

        Returns the stored header, the number of rows evaluated, the evaluation cost, the evaluated keys, the keys
        whose earlier evaluation this refresh supersedes (None: every row) and the fields of the delta breakdown.
        """
        (source_id, key_field), = view.source_keys.items()
        updated_header = replace(view, source_versions=dict(source_versions))
        if action is MaintenanceAction.KEYED_REFRESH:
            if not source_deltas or source_id not in source_deltas or context.changed_source_ids != {source_id}:
                raise ValueError("KEYED_REFRESH requires one changed source with a delta.")
            delta = source_deltas[source_id]
            # Updates that leave the filter's inputs unchanged keep their decision and need no LLM call.
            relevant_updates, content_only_updates = self._split_updates(view, source_id, delta)
            evaluate_rows = [*delta.inserted_rows, *relevant_updates]
            evaluation_started = perf_counter()
            evaluated, execution_cost = self._evaluate_filter(view, source_id, evaluate_rows)
            evaluation_secs = perf_counter() - evaluation_started
            details = {
                "inserted_rows": len(delta.inserted_rows),
                "relevant_updated_rows": len(relevant_updates),
                "content_only_updated_rows": len(content_only_updates),
                "deleted_rows": len(delta.deleted_keys),
            }
            inserted = delta.inserted_rows
            if len(inserted) > 1:
                # Append new rows in source order, as a full rebuild would place them.
                position = {
                    str(row[key_field]): index
                    for index, row in enumerate(_dataset_rows(sources[source_id]))
                }
                inserted = sorted(inserted, key=lambda row: position[str(row[key_field])])
            updated = self.storage.apply_annotated_delta(
                updated_header,
                changed_rows=[*relevant_updates, *inserted],
                decisions=evaluated,
                deleted_keys=delta.deleted_keys,
                expected_view_version=view.view_version,
                content_only_rows=content_only_updates,
            )
        elif action is MaintenanceAction.FULL_REFRESH:
            evaluate_rows = _dataset_rows(sources[source_id])
            evaluation_started = perf_counter()
            evaluated, execution_cost = self._evaluate_filter(view, source_id, evaluate_rows)
            evaluation_secs = perf_counter() - evaluation_started
            details = {"inserted_rows": len(evaluate_rows)}
            updated = self.storage.replace_annotated_rows(
                updated_header,
                source_rows=evaluate_rows,
                decisions=evaluated,
                expected_view_version=view.view_version,
            )
        else:
            raise NotImplementedError(f"Unsupported maintenance action: {action!r}.")
        evaluated_keys = [str(row[key_field]) for row in evaluate_rows]
        if action is MaintenanceAction.FULL_REFRESH:
            overwritten_keys = None
        else:
            overwritten_keys = [str(row[key_field]) for row in relevant_updates] + [
                str(key) for key in delta.deleted_keys
            ]
        details["evaluation_latency_secs"] = evaluation_secs
        return updated, len(evaluate_rows), execution_cost, evaluated_keys, overwritten_keys, details

    def _filter_input_fields(self, view: MaterializedViewMetadata) -> set[str] | None:
        """Source fields the view's filter reads (its ``depends_on``); None means all."""
        node = self.query_store.load(view.query_id).get_node(view.filter_node_id)
        fields = {field.split(".")[-1] for field in node.depends_on or ()}
        return fields or None

    def _split_updates(
        self,
        view: MaterializedViewMetadata,
        source_id: str,
        delta: DatasetDelta,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split updated rows into (filter inputs changed, only other columns changed).

        Without a refresh baseline or a declared ``depends_on``, every update counts as changing the filter inputs.
        """
        fields = self._filter_input_fields(view)
        baseline = self._view_source_snapshots.get((view.view_id, source_id))
        if fields is None or baseline is None:
            return list(delta.updated_rows), []
        key_field = view.source_keys[source_id]
        before_by_key = baseline.rows_by_key

        def inputs(row: Mapping[str, Any]) -> str:
            return compute_row_hash({field: row.get(field) for field in sorted(fields)})

        relevant, content_only = [], []
        for row in delta.updated_rows:
            before = before_by_key.get(str(row[key_field]))
            if before is None or inputs(before.row) != inputs(row):
                relevant.append(row)
            else:
                content_only.append(row)
        return relevant, content_only

    def _evaluate_filter(
        self,
        view: MaterializedViewMetadata,
        source_id: str,
        rows: list[dict[str, Any]],
    ) -> tuple[dict[str, bool], float]:
        """Run the view's stored filter on ``rows``; return key -> decision and the cost."""
        if not rows:
            return {}, 0.0
        key_field = view.source_keys[source_id]
        query = self.query_store.reconstruct(
            view.query_id,
            sources={
                source_id: MemoryDataset(
                    id=source_id,
                    vals=rows,
                    schema=self._sources[source_id].manager.schema,
                )
            },
        )
        result = query.run(self._query_config_for_origin(ExecutionOrigin.MV_MAINTENANCE))
        kept = {str(record[key_field]) for record in result.to_df().to_dict(orient="records")}
        cost = result.execution_stats.total_execution_cost if result.execution_stats is not None else 0.0
        return {str(row[key_field]): str(row[key_field]) in kept for row in rows}, cost

    def _record_maintenance_result(self, result: ViewMaintenanceResult) -> ViewMaintenanceResult:
        with self._maintenance_count_lock:
            self._record_maintenance_result_locked(result)
        if self.report_maintenance:
            logger.info(
                f"MV maintenance: view={result.view.view_id} "
                f"action={result.action.value} cost_usd={result.cost_usd:.8f} "
                f"latency_secs={result.latency_secs:.6f} "
                f"updates_covered={result.updates_covered}"
            )
        return result

    def _record_maintenance_result_locked(self, result: ViewMaintenanceResult) -> None:
        self.maintenance_history.append(result)
        if result.phase == "execution":
            # The decided refresh has run: release its reservation.
            self._decided_unexecuted_views.discard(result.view.view_id)
        if result.action is not MaintenanceAction.NOOP and result.rows_written > 0:
            # Only refreshes that ran the filter are recorded as maintenance events.
            self.storage.record_maintenance_event(
                result.view.view_id,
                window_id=self.workload_window_id,
                action=result.action.value,
                updates_covered=result.updates_covered,
                cost_usd=result.cost_usd,
                latency_secs=result.latency_secs,
                rows_written=result.rows_written,
                reason=result.reason,
            )

    def _query_config_for_origin(self, origin: ExecutionOrigin) -> QueryProcessorConfig:
        """Return a copy of the execution config tagged with ``origin``."""
        config = (
            self.query_config.copy()
            if self.query_config is not None
            else QueryProcessorConfig(progress=False, verbose=False)
        )
        config.execution_origin = origin
        if origin is ExecutionOrigin.MV_MAINTENANCE:
            # Maintenance runs the filter itself; it must not reuse another, possibly stale, view.
            config.semmv.enabled = False
        return config

    def maintain_source(
        self,
        source: DataManager,
        *,
        target_view_ids: Collection[str] | None = None,
        force_refresh: bool = False,
        decided: bool = False,
        update_counts_by_view: Mapping[str, int] | None = None,
        pending_since_by_view: Mapping[str, float] | None = None,
    ) -> list[ViewMaintenanceResult]:
        """Maintain the views affected by one changed source.

        ``target_view_ids`` restricts the work to the given views; ``None`` maintains every view of the source.
        """
        self.register_source(source)
        views = self.storage.load_views_by_source(source.id)
        if not views:
            return []  # no view reads this source
        changed_dataset = source.get_data()
        changed_snapshot = load_source_snapshot(changed_dataset, source.source_key)
        known_versions = {source.id: changed_snapshot.source_version}
        results = []
        requested_view_ids = None if target_view_ids is None else set(target_view_ids)

        for view in views:
            if requested_view_ids is not None and view.view_id not in requested_view_ids:
                continue
            stored_query = self.query_store.load(view.query_id)
            self._validate_registered_source_keys(view, stored_query.source_ids)
            # Pass the snapshotted dataset, so the rows read are the rows the delta covers.
            sources, versions = self._resolve_registered_sources(
                stored_query.source_ids,
                known_versions=known_versions,
                known_datasets={source.id: changed_dataset},
            )
            previous_snapshot = self._view_source_snapshots.get((view.view_id, source.id))
            source_deltas = (
                {source.id: diff_source_snapshots(previous_snapshot, changed_snapshot)}
                if previous_snapshot is not None
                else None
            )
            result = self.maintain_view(
                view.view_id,
                sources=sources,
                source_versions=versions,
                source_deltas=source_deltas,
                force_refresh=force_refresh,
                decided=decided,
                pending_since=(pending_since_by_view or {}).get(view.view_id),
                updates_covered=(
                    update_counts_by_view.get(view.view_id, 1)
                    if update_counts_by_view is not None
                    else 1
                ),
            )
            results.append(result)
            if result.refreshed:
                self._view_source_snapshots[(view.view_id, source.id)] = changed_snapshot
        return results

    def decide_maintenance(self, source_id: str, view_ids: Collection[str]) -> dict[str, bool]:
        """Decide, when an update arrives, whether each view will be maintained.

        A deferred view is logged as a NOOP result and is refreshed only if a query later needs it. The decision
        is made without reading the source, so the selector cannot depend on the contents of the delta.
        """
        decisions: dict[str, bool] = {}
        for view_id in view_ids:
            decision_started = perf_counter()
            view = self.storage.get_view(view_id)
            if view is None or source_id not in view.source_versions:
                continue
            changed = {**view.source_versions, source_id: f"{view.source_versions[source_id]}+pending-update"}
            stored_query = self.query_store.load(view.query_id)
            # An empty placeholder delta tells the selector that a delta will be available at execution.
            placeholder = (
                {source_id: DatasetDelta(inserted_rows=[], deleted_keys=[], updated_rows=[], unchanged_keys=[])}
                if (view_id, source_id) in self._view_source_snapshots
                else None
            )
            # Read the maintenance count, decide and reserve under one lock.
            with self._maintenance_count_lock:
                decision = self.selector.select(
                    self._build_maintenance_context(
                        view, stored_query, current_source_versions=changed, source_deltas=placeholder,
                        count_decided_refresh=True,
                    )
                )
                decisions[view_id] = decision.action is not MaintenanceAction.NOOP
                if decisions[view_id]:
                    # One pending refresh, however many decisions it absorbs.
                    self._decided_unexecuted_views.add(view_id)
            self.record_maintenance_decision(
                source_id, view_id, maintain=decisions[view_id], reason=decision.reason,
                latency_secs=perf_counter() - decision_started,
            )
            if not decisions[view_id]:
                self._record_maintenance_result(
                    ViewMaintenanceResult(
                        refreshed=False,
                        view=view,
                        previous_source_versions=view.source_versions,
                        current_source_versions=changed,
                        reason=decision.reason,
                        action=decision.action,
                        phase="update_decision",
                    )
                )
        return decisions

    def record_maintenance_decision(
        self,
        source_id: str,
        view_id: str,
        *,
        maintain: bool,
        reason: str,
        latency_secs: float = 0.0,
    ) -> None:
        """Log one update-time policy decision (maintain in the background or defer)."""
        with self._maintenance_usage_lock:
            self.maintenance_decisions.append({
                "at": monotonic(),
                "source_id": source_id,
                "view_id": view_id,
                "maintain": maintain,
                "reason": reason,
                "decision_latency_secs": latency_secs,
            })

    def record_source_update(
        self,
        source_id: str,
        change: SourceChange | None = None,
    ) -> tuple[tuple[str, ...], set[str]]:
        """Record one source mutation in the workload history.

        Returns every dependent view and the subset whose filter has to run again; only that subset is counted
        as updated.
        """
        views = self.storage.load_views_by_source(source_id)
        evaluated = {view.view_id for view in views if self._change_needs_evaluation(view, change)}
        for view_id in sorted(evaluated):
            self.storage.record_workload_event(
                view_id,
                window_id=self.workload_window_id,
                update_delta=1,
            )
        return tuple(view.view_id for view in views), evaluated

    def _change_needs_evaluation(self, view: MaterializedViewMetadata, change: SourceChange | None) -> bool:
        """Whether ``change`` makes the view's filter run (unknown changes do)."""
        if change is None or change.inserted:
            return True
        if not change.updated_columns:
            return False  # deletes only: nothing is evaluated
        fields = self._filter_input_fields(view)
        return fields is None or bool(fields & change.updated_columns)

    def estimate_refresh(
        self,
        view_id: str,
        source_id: str,
        source_version: str,
    ) -> RefreshEstimate | None:
        """Estimate the refresh that would make one view current, without running it.

        Returns ``None`` when the view cannot be refreshed to ``source_version`` or the refresh cannot be priced;
        the view must then not be reused.
        """
        view = self.storage.get_view(view_id)
        if view is None or not view.readable:
            return None
        registered = self._sources.get(source_id)
        if registered is None or registered.manager.source_key is None:
            return None
        current_snapshot = load_source_snapshot(
            registered.manager.get_data(),
            registered.manager.source_key,
        )
        if current_snapshot.source_version != source_version:
            # The source changed again after planning resolved its version.
            return None
        current_versions = {source_id: source_version}
        if view.source_versions == current_versions:
            return RefreshEstimate(source_id, source_version, MaintenanceAction.NOOP, 0, 0.0, 0.0)

        stored_query = self.query_store.load(view.query_id)
        previous_snapshot = self._view_source_snapshots.get((view_id, source_id))
        source_deltas = (
            {source_id: diff_source_snapshots(previous_snapshot, current_snapshot)}
            if previous_snapshot is not None
            else None
        )
        context = self._build_maintenance_context(
            view,
            stored_query,
            current_source_versions=current_versions,
            source_deltas=source_deltas,
        )
        action = select_supported_refresh(context)
        if action is MaintenanceAction.KEYED_REFRESH:
            delta = source_deltas[source_id]
            relevant_updates, _ = self._split_updates(view, source_id, delta)
            refresh_rows = [*delta.inserted_rows, *relevant_updates]
        else:
            refresh_rows = [row.row for row in current_snapshot.rows]
        if not refresh_rows:
            return RefreshEstimate(source_id, source_version, action, 0, 0.0, 0.0)

        from palimpzest.semmv.cost.costmodel import estimate_query_cost

        refresh_query = self.query_store.reconstruct(
            view.query_id,
            sources={
                source_id: MemoryDataset(
                    id=source_id,
                    vals=refresh_rows,
                    schema=registered.manager.schema,
                )
            },
        )
        try:
            estimate = estimate_query_cost(
                refresh_query,
                self._query_config_for_origin(ExecutionOrigin.MV_MAINTENANCE),
            )
        except Exception as exc:  # noqa: BLE001 - an unpriceable refresh disables reuse, not the query
            logger.warning("Could not estimate the refresh of MV %s: %s", view_id, exc)
            return None
        probe = self._scheduled_refresh_probe
        scheduled = probe is not None and probe(view_id)
        return RefreshEstimate(
            source_id=source_id,
            source_version=source_version,
            action=action,
            rows=len(refresh_rows),
            cost_usd=0.0 if scheduled else estimate.cost_usd,
            time_secs=estimate.time_secs,
            maintenance_cost_usd=estimate.cost_usd,
            scheduled=scheduled,
        )

    def record_reuse(
        self,
        view_id: str,
        reexecution_cost_usd: float,
        reuse_cost_usd: float,
    ) -> None:
        """Record fresh and rewritten costs for a selected query/view pair."""
        self._mark_view_reused(view_id)
        self.reuse_history.record_applied_reuse(
            view_id,
            reexecution_cost_usd,
            reuse_cost_usd,
        )

    def record_rewrite_estimate(
        self,
        view_id: str,
        estimate: ReuseCostEstimate,
        *,
        query_execution_id: str | None = None,
        relation: str | None = None,
        strategy: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AppliedReuseRecord:
        """Record one optimizer-selected rewrite and its cost estimate in the reuse history."""
        self._mark_view_reused(view_id)
        return self.reuse_history.record_applied_rewrite(
            view_id,
            estimate,
            query_execution_id=query_execution_id,
            relation=relation,
            strategy=strategy,
            metadata=metadata,
        )

    def record_unselected_reuse_candidates(
        self,
        execution_id: str | None,
        candidates: list[dict[str, Any]],
    ) -> None:
        """Log validated views a query did not reuse (diagnostic, not reuse history)."""
        window_id = self.workload_window_id
        with self._maintenance_usage_lock:
            self.unselected_reuse_candidates.extend(
                {**candidate, "query_execution_id": execution_id, "window_id": window_id}
                for candidate in candidates
            )

    def _account_refresh_usage(
        self,
        view_id: str,
        *,
        evaluated_keys: list[str],
        overwritten_keys: list[str] | None,
        cost_usd: float,
        proactive: bool,
    ) -> None:
        """Track which proactively evaluated rows a query later uses.

        ``overwritten_keys`` are the rows whose earlier, still unused evaluation this refresh supersedes (None:
        every row); only ``proactive`` refreshes register their evaluated rows.
        """
        with self._maintenance_usage_lock:
            pending = self._pending_refreshed_rows.setdefault(view_id, {})
            superseded = list(pending) if overwritten_keys is None else [k for k in overwritten_keys if k in pending]
            for key in superseded:
                self._refresh_usage[pending.pop(key)]["overwritten"] += 1
            if proactive and evaluated_keys:
                refresh_id = len(self._refresh_usage)
                self._refresh_usage[refresh_id] = {
                    "rows": len(evaluated_keys),
                    "cost_per_row": cost_usd / len(evaluated_keys),
                    "used": 0,
                    "overwritten": 0,
                }
                for key in evaluated_keys:
                    pending[key] = refresh_id

    def _mark_view_reused(self, view_id: str) -> None:
        """Count every pending proactively evaluated row of the view as used."""
        with self._maintenance_usage_lock:
            for refresh_id in self._pending_refreshed_rows.pop(view_id, {}).values():
                self._refresh_usage[refresh_id]["used"] += 1

    def maintenance_usage_summary(self) -> dict[str, float]:
        """Summarize how many proactively evaluated rows have been used so far.

        Wasted rows were overwritten before any reuse or are still unused; a refresh is unused when none of its
        rows was used.
        """
        with self._maintenance_usage_lock:
            usages = list(self._refresh_usage.values())
        evaluated = sum(u["rows"] for u in usages)
        used = sum(u["used"] for u in usages)
        overwritten = sum(u["overwritten"] for u in usages)
        never_used = evaluated - used - overwritten
        return {
            "proactive_evaluated_rows": int(evaluated),
            "used_rows": int(used),
            "overwritten_rows": int(overwritten),
            "never_used_rows": int(never_used),
            "wasted_rows": int(overwritten + never_used),
            "wasted_cost_usd": sum(u["cost_per_row"] * (u["rows"] - u["used"]) for u in usages),
            "unused_refresh_count": sum(1 for u in usages if u["used"] == 0),
        }

    def reset_maintenance_usage_metrics(self) -> None:
        """Clear the usage counters of proactive maintenance."""
        with self._maintenance_usage_lock:
            self._pending_refreshed_rows.clear()
            self._refresh_usage.clear()

    def _build_maintenance_context(
        self,
        view: MaterializedViewMetadata,
        query: StoredQuery,
        *,
        current_source_versions: Mapping[str, str],
        source_deltas: Mapping[str, DatasetDelta] | None = None,
        count_decided_refresh: bool = False,
    ) -> MaintenanceContext:
        """Load the workload history of one view into the context a selector reads.

        ``count_decided_refresh`` adds a decided refresh that has not run yet to ``maintenance_count``.
        """
        reuse_history, update_history = self.storage.load_workload_history(
            view.view_id,
            before_window_id=self.workload_window_id,
            limit=self.workload_history_windows,
        )
        saving_history, maintenance_cost_history = self.storage.load_workload_value_history(
            view.view_id,
            before_window_id=self.workload_window_id,
            limit=self.workload_history_windows,
        )
        maintenance_cost_per_update = self.storage.load_maintenance_cost_per_update(
            view.view_id,
            before_window_id=self.workload_window_id,
            window_limit=self.workload_history_windows,
        )
        return MaintenanceContext(
            view=view,
            query=query,
            current_source_versions=dict(current_source_versions),
            source_deltas=(dict(source_deltas) if source_deltas is not None else None),
            reuse_history=reuse_history,
            update_history=update_history,
            reuse_saving_history_usd=saving_history,
            maintenance_cost_history_usd=maintenance_cost_history,
            maintenance_cost_per_update_usd=maintenance_cost_per_update,
            maintenance_count=self._maintenance_count(view.view_id, count_decided_refresh=count_decided_refresh),
        )

    def _maintenance_count(self, view_id: str, *, count_decided_refresh: bool = True) -> int:
        """Executed maintenances, plus (by default) a decided refresh that has not run yet."""
        with self._maintenance_count_lock:
            pending = count_decided_refresh and view_id in self._decided_unexecuted_views
            return self.storage.load_maintenance_count(view_id) + pending

    @property
    def workload_window_id(self) -> int:
        return self.reuse_history.current_window_id

    @property
    def queries_in_current_window(self) -> int:
        """Number of successful queries accumulated in the open window."""
        with self._workload_window_lock:
            return self._queries_in_current_window

    def record_query_completion(self, execution_id: str | None = None) -> int:
        """Count one completed query and close the workload window when it is full.

        Returns the ID of the window that is open afterwards; ``execution_id`` is ignored.
        """
        del execution_id
        with self._workload_window_lock:
            self._queries_in_current_window += 1
            if self._queries_in_current_window >= self.workload_window_size:
                self.reuse_history.advance_window()
                self._queries_in_current_window = 0
            return self.workload_window_id

    def _validate_registered_source_keys(
        self,
        view: MaterializedViewMetadata,
        source_ids: list[str],
    ) -> None:
        """Raise if a registered source's key differs from the key stored with the view."""
        for source_id in source_ids:
            if source_id not in self._sources or source_id not in view.source_keys:
                continue
            current_key = self._sources[source_id].manager.source_key
            expected_key = view.source_keys[source_id]
            if current_key != expected_key:
                raise ValueError(
                    f"Source key mismatch for {source_id!r}; "
                    f"view expects {expected_key!r}, registered source uses {current_key!r}."
                )

    def _resolve_registered_sources(
        self,
        source_ids: list[str],
        *,
        known_versions: Mapping[str, str] | None = None,
        known_datasets: Mapping[str, Dataset] | None = None,
    ) -> tuple[dict[str, Dataset], dict[str, str]]:
        missing = sorted(set(source_ids) - set(self._sources))
        if missing:
            raise ValueError(
                "Cannot maintain a multi-source view until all sources are registered; "
                f"missing={missing}. Configure each DataManager's source_key and call register_source()."
            )

        versions = dict(known_versions or {})
        sources: dict[str, Dataset] = {}
        for source_id in source_ids:
            registration = self._sources[source_id]
            dataset = (known_datasets or {}).get(source_id)
            if dataset is None:
                dataset = registration.manager.get_data()
            sources[source_id] = dataset
            if source_id not in versions:
                snapshot = load_source_snapshot(dataset, registration.manager.source_key)
                versions[source_id] = snapshot.source_version
        return sources, {source_id: versions[source_id] for source_id in source_ids}

    def _get_view(self, view_id: str) -> MaterializedViewMetadata:
        view = self.storage.get_view(view_id)
        if view is None:
            raise KeyError(f"Unknown materialized view: {view_id!r}.")
        return view

    def _resolve_source_versions(
        self,
        query: Dataset,
        source_ids: list[str],
        *,
        source_versions: Mapping[str, str] | None,
        source_key: str | None,
    ) -> dict[str, str]:
        if source_versions is not None:
            versions = dict(source_versions)
            expected = set(source_ids)
            if set(versions) != expected:
                raise ValueError(
                    "source_versions do not match query sources; "
                    f"missing={sorted(expected - set(versions))}, "
                    f"unexpected={sorted(set(versions) - expected)}."
                )
            return versions
        if all(source_id in self._sources for source_id in source_ids):
            versions = {}
            for source_id in source_ids:
                source = self._sources[source_id].manager
                if source.source_key is None:  # guarded by register_source()
                    raise ValueError(f"Registered source {source_id!r} has no source_key.")
                snapshot = load_source_snapshot(source.get_data(), source.source_key)
                versions[source_id] = snapshot.source_version
            return versions
        if source_key is None:
            raise ValueError(
                "Register each query source with a configured source_key, or pass "
                "source_versions; a single-source query may also pass source_key to create_view."
            )
        if len(source_ids) != 1:
            raise ValueError("source_key shorthand only supports single-source queries.")
        snapshot = load_source_snapshot(query, source_key)
        return {snapshot.source_id: snapshot.source_version}

    @staticmethod
    def _validate_source_versions(view: MaterializedViewMetadata, versions: dict[str, str]) -> None:
        expected = set(view.source_ids)
        actual = set(versions)
        if actual != expected:
            raise ValueError(
                "source_versions do not match the materialized view; "
                f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}."
            )

    def _resolve_source_keys(
        self,
        source_ids: list[str],
        *,
        source_key: str | None,
    ) -> dict[str, str]:
        keys = {
            source_id: self._sources[source_id].manager.source_key
            for source_id in source_ids
            if source_id in self._sources
        }
        if len(keys) == len(source_ids):
            return {source_id: key for source_id, key in keys.items() if key is not None}
        if source_key is not None and len(source_ids) == 1:
            return {source_ids[0]: source_key}
        return {}


def _root_rows(query: Dataset) -> list[dict[str, Any]]:
    """Return every row of the query's single root dataset, in source order."""
    roots = query._get_root_datasets()
    if len(roots) != 1:
        raise ValueError(f"Annotated views require exactly one root dataset; found {len(roots)}.")
    return _dataset_rows(next(iter(roots.values())))


def _dataset_rows(dataset) -> list[dict[str, Any]]:
    """Return every row of one root dataset, in source order."""
    return [dict(dataset[index]) for index in range(len(dataset))]
