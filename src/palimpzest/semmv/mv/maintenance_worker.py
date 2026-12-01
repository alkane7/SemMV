"""Background worker that refreshes materialized views after source changes, on a single thread."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from queue import Empty, Queue
from threading import Condition, Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING, Collection
from uuid import uuid4

from palimpzest.semmv.mv.maintenance_metrics import (
    BackgroundMaintenanceMetric,
    BackgroundMaintenanceMetrics,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from palimpzest.core.data.datamanager.datamanager import DataManager
    from palimpzest.semmv.mv.mv_manager import MVManager, ViewMaintenanceResult


@dataclass(frozen=True)
class BackgroundMaintenanceJob:
    """One source change submitted to the worker, or the coalesced batch of changes that ran together."""

    job_id: str
    source_id: str
    view_ids: tuple[str, ...] = ()
    update_count: int = 1
    coalesced_job_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackgroundMaintenanceOutcome:
    """Result of one executed maintenance batch: per-view results, or the error that stopped it."""

    job: BackgroundMaintenanceJob
    results: tuple[ViewMaintenanceResult, ...] = ()
    error: BaseException | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


class MaintenanceTimingMode(str, Enum):
    """When maintenance the policy chose becomes runnable.

    ``LATENCY_FIRST`` runs it immediately, ``COST_FIRST`` defers everything until a query needs the view
    or a forced flush, and ``ADAPTIVE`` first waits one batching window per view.
    """

    LATENCY_FIRST = "latency_first"
    COST_FIRST = "cost_first"
    ADAPTIVE = "adaptive"


@dataclass
class _PendingSourceWork:
    """The pending maintenance work of one source, coalesced over its unmaintained changes."""

    source: DataManager
    source_id: str
    view_update_counts: dict[str, int]
    job_ids: list[str]
    unreported_update_count: int
    counted_job_count: int
    first_enqueued_at: float
    last_enqueued_at: float
    queued: bool = False
    force_refresh: bool = False
    # Time of the oldest unmaintained update per view: the start of that view's batching window.
    view_first_pending_at: dict[str, float] = field(default_factory=dict)
    # Policy decision per view: True = maintain in the background, False = defer until a query needs it.
    view_maintain: dict[str, bool] = field(default_factory=dict)
    # Views maintained only to apply changes that need no LLM call (deletes, columns the filter ignores).
    view_free_sync: set[str] = field(default_factory=set)
    # Pending updates per view that need the filter to run; view_update_counts counts every notification.
    view_evaluated_update_counts: dict[str, int] = field(default_factory=dict)


class MaintenanceWorker:
    """Coalesce source changes per source and refresh the affected views one at a time on a daemon thread.

    It provides ``register_source`` and ``notify_source_changed``, so it can be passed to a ``DataManager``
    as ``mv_engine``; the first notification starts the thread.
    """

    def __init__(
        self,
        manager: MVManager,
        *,
        thread_name: str = "semmv-maintenance",
        scheduling_delay_secs: float = 0.01,
        batching_latency_multiplier: float = 1.0,
        max_batching_delay_secs: float = 2.0,
        timing_mode: MaintenanceTimingMode = MaintenanceTimingMode.ADAPTIVE,
        metrics: BackgroundMaintenanceMetrics | None = None,
    ) -> None:
        if not isfinite(scheduling_delay_secs) or scheduling_delay_secs < 0:
            raise ValueError("scheduling_delay_secs must be non-negative.")
        if not isfinite(batching_latency_multiplier) or batching_latency_multiplier < 0:
            raise ValueError("batching_latency_multiplier must be non-negative.")
        if not isfinite(max_batching_delay_secs) or max_batching_delay_secs < 0:
            raise ValueError("max_batching_delay_secs must be non-negative.")
        self.manager = manager
        self.thread_name = thread_name
        # Batching window of a view that has no measured refresh latency yet.
        self.scheduling_delay_secs = scheduling_delay_secs
        self.batching_latency_multiplier = batching_latency_multiplier
        self.max_batching_delay_secs = max_batching_delay_secs
        self.timing_mode = MaintenanceTimingMode(timing_mode)
        self.metrics = metrics or BackgroundMaintenanceMetrics()
        self.outcomes: list[BackgroundMaintenanceOutcome] = []
        # The queue holds source IDs (None stops the thread); the work itself is in _pending_by_source.
        self._queue: Queue[str | None] = Queue()
        self._condition = Condition()
        self._lifecycle_lock = Lock()
        self._thread: Thread | None = None
        self._pending_jobs = 0
        self._accepting = True
        self._priority_generation = 0
        self._priority_views: dict[str, int] = {}
        self._priority_requested_at: dict[str, float] = {}
        self._pending_by_source: dict[str, _PendingSourceWork] = {}
        # view_id -> (total, count) of refresh latencies, used for the batching window.
        self._view_latency: dict[str, tuple[float, int]] = {}
        # Views whose batch is executing now.
        self._running_view_ids: set[str] = set()
        self.manager.view_access_coordinator.set_query_wait_callback(self._on_query_wait)
        self.manager.set_scheduled_refresh_probe(self.has_scheduled_refresh)

    def register_source(self, source: DataManager) -> None:
        """Register the source with the manager; this is not queued."""
        self.manager.register_source(source)

    def start(self) -> None:
        """Start the daemon thread. Repeated calls are harmless."""
        with self._lifecycle_lock:
            if not self._accepting:
                raise RuntimeError("MaintenanceWorker has been shut down.")
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = Thread(target=self._run, name=self.thread_name, daemon=True)
            self._thread.start()

    def notify_source_changed(self, source: DataManager) -> BackgroundMaintenanceJob:
        """Record a source change, decide per view whether to maintain or defer, and queue the work."""
        self.start()
        view_ids, evaluated_view_ids = self.manager.record_source_update(
            source.id, getattr(source, "last_change", None),
        )
        self.manager.view_access_coordinator.mark_updates_pending(view_ids)
        # Views whose filter need not run again are maintained without a policy decision.
        decisions: dict[str, bool | None] = dict.fromkeys(view_ids, None)  # None: no policy decision
        to_decide = [view_id for view_id in view_ids if view_id in evaluated_view_ids]
        # The views are already marked pending, so a failed decision falls back to maintaining them.
        try:
            decisions.update(self.manager.decide_maintenance(source.id, to_decide))
        except Exception as exc:  # noqa: BLE001 - falls back to maintaining
            logger.warning("Maintenance decision failed for %s; maintaining: %s", source.id, exc)
            for view_id in to_decide:
                decisions[view_id] = True
                self.manager.record_maintenance_decision(
                    source.id, view_id, maintain=True, reason=f"decision_failed:{type(exc).__name__}",
                )
        job = BackgroundMaintenanceJob(
            job_id=uuid4().hex,
            source_id=source.id,
            view_ids=view_ids,
        )
        with self._condition:
            if not self._accepting:
                self.manager.view_access_coordinator.mark_updates_completed(
                    view_ids,
                    error=RuntimeError("Maintenance worker stopped before accepting the update."),
                )
                raise RuntimeError("MaintenanceWorker is not accepting jobs.")
            now = monotonic()
            work = self._pending_by_source.get(source.id)
            if work is None:
                work = _PendingSourceWork(
                    source=source,
                    source_id=source.id,
                    view_update_counts={},
                    job_ids=[],
                    unreported_update_count=0,
                    counted_job_count=0,
                    first_enqueued_at=now,
                    last_enqueued_at=now,
                )
                self._pending_by_source[source.id] = work
            else:
                work.source = source
                work.last_enqueued_at = now
            work.job_ids.append(job.job_id)
            if evaluated_view_ids:  # only updates that need an LLM call are counted
                work.unreported_update_count += 1
            if work.queued:
                self._pending_jobs += 1
                work.counted_job_count += 1
            for view_id in view_ids:
                had_pending = view_id in work.view_update_counts
                work.view_update_counts[view_id] = work.view_update_counts.get(view_id, 0) + 1
                work.view_first_pending_at.setdefault(view_id, now)
                if view_id in evaluated_view_ids:
                    work.view_evaluated_update_counts[view_id] = work.view_evaluated_update_counts.get(view_id, 0) + 1
                self._merge_view_decision(work, view_id, decisions.get(view_id), had_pending=had_pending)
            if self.timing_mode in {
                MaintenanceTimingMode.LATENCY_FIRST,
                MaintenanceTimingMode.ADAPTIVE,
            } and (not work.view_update_counts or any(work.view_maintain.values())):
                # Queue only work the policy decided to maintain; deferred views wait for a query.
                self._enqueue_source_locked(work)
            # Wake the adaptive wait: the new work may have the earliest deadline.
            self._condition.notify_all()
        return job

    def has_scheduled_refresh(self, view_id: str) -> bool:
        """Whether the view will be refreshed without a query: its refresh is running or queued."""
        with self._condition:
            if view_id in self._running_view_ids:
                return True
            if self.timing_mode is MaintenanceTimingMode.COST_FIRST:
                return False
            return any(
                work.queued and work.view_maintain.get(view_id, False)
                for work in self._pending_by_source.values()
            )

    @staticmethod
    def _merge_view_decision(
        work: _PendingSourceWork,
        view_id: str,
        decision: bool | None,
        *,
        had_pending: bool,
    ) -> None:
        """Fold one update's decision into the view's pending state.

        ``decision`` is True (maintain), False (defer) or None (a change that needs no LLM call). A decision
        to maintain is never withdrawn, and a no-LLM change is applied in the background only while nothing
        deferred is pending for the view.
        """
        decided = work.view_maintain.get(view_id, False) and view_id not in work.view_free_sync
        if decision is True or decided:
            work.view_maintain[view_id] = True
            work.view_free_sync.discard(view_id)
        elif decision is False:
            work.view_maintain[view_id] = False
            work.view_free_sync.discard(view_id)
        elif not had_pending or view_id in work.view_free_sync:
            work.view_maintain[view_id] = True
            work.view_free_sync.add(view_id)
        # else: a no-LLM change on a deferred view stays deferred.

    def _on_query_wait(self, view_ids: Collection[str]) -> None:
        """Callback of the view access coordinator: a query waits for these views."""
        self.prioritize_views(view_ids)

    def prioritize_views(self, view_ids: Collection[str]) -> None:
        """Make the pending work of these views runnable and run it before other work."""
        with self._condition:
            self._priority_generation += 1
            generation = self._priority_generation
            requested_at = monotonic()
            for view_id in view_ids:
                self._priority_views[view_id] = generation
                self._priority_requested_at.setdefault(view_id, requested_at)
            self._activate_pending_sources_locked(view_ids=view_ids)
            self._condition.notify_all()

    def _enqueue_source_locked(self, work: _PendingSourceWork) -> None:
        """Queue the source unless it is already queued, and count its jobs as pending."""
        if work.queued:
            return
        # Deferred work is not counted in _pending_jobs until it becomes runnable.
        uncounted_jobs = len(work.job_ids) - work.counted_job_count
        self._pending_jobs += uncounted_jobs
        work.counted_job_count += uncounted_jobs
        work.queued = True
        self._queue.put(work.source_id)

    def _activate_pending_sources_locked(
        self,
        *,
        view_ids: Collection[str] | None = None,
        force_refresh: bool = False,
    ) -> None:
        """Queue the pending work of every source (or of the sources of ``view_ids``); the caller holds the lock."""
        requested = None if view_ids is None else set(view_ids)
        for work in self._pending_by_source.values():
            if (
                requested is None
                or requested.intersection(work.view_update_counts)
            ):
                work.force_refresh = work.force_refresh or force_refresh
                self._enqueue_source_locked(work)

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Wait until queued and running work has finished; return False on timeout.

        Deferred work is not waited for.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative or None.")
        deadline = None if timeout is None else monotonic() + timeout
        with self._condition:
            while self._pending_jobs:
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
        return True

    def flush(
        self,
        timeout: float | None = None,
        *,
        include_deferred: bool = False,
    ) -> tuple[BackgroundMaintenanceOutcome, ...]:
        """Wait for runnable work and return all outcomes so far; raise ``TimeoutError`` on timeout.

        Deferred work is left unmaintained unless ``include_deferred=True``, which forces its refresh.
        """
        if include_deferred:
            with self._condition:
                self._activate_pending_sources_locked(force_refresh=True)
                self._condition.notify_all()
        if not self.wait_until_idle(timeout=timeout):
            raise TimeoutError("Background maintenance did not become idle.")
        return tuple(self.outcomes)

    def raise_errors(self) -> None:
        """Raise the first error captured from a maintenance batch, if any."""
        for outcome in self.outcomes:
            if outcome.error is not None:
                raise RuntimeError(
                    f"Background maintenance job {outcome.job.job_id} failed."
                ) from outcome.error

    def shutdown(
        self,
        *,
        wait: bool = True,
        timeout: float | None = None,
        drain_deferred: bool = False,
    ) -> None:
        """Stop after the queued work; deferred work is discarded unless ``drain_deferred`` is set."""
        with self._lifecycle_lock:
            if not self._accepting:
                thread = self._thread
            else:
                with self._condition:
                    if drain_deferred:
                        self._activate_pending_sources_locked(force_refresh=True)
                    else:
                        for source_id, work in tuple(self._pending_by_source.items()):
                            if not work.queued:
                                del self._pending_by_source[source_id]
                    self._accepting = False
                    # Wake the adaptive wait: queued work runs now, not at its deadline.
                    self._condition.notify_all()
                thread = self._thread
                if thread is not None:
                    self._queue.put(None)
        if wait and thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise TimeoutError("Background maintenance worker did not stop in time.")

    def _run(self) -> None:
        while True:
            first_source_id = self._queue.get()
            if first_source_id is None:
                self._queue.task_done()
                return

            if self.timing_mode is MaintenanceTimingMode.ADAPTIVE:
                self._wait_for_due_work()

            # Drain the sources queued now; later notifications are handled in the next round.
            queued_source_ids = [first_source_id]
            stop_after_batch = False
            with self._condition:
                while True:
                    try:
                        queued = self._queue.get_nowait()
                    except Empty:
                        break
                    if queued is None:
                        self._queue.task_done()
                        stop_after_batch = True
                        break
                    queued_source_ids.append(queued)

                # Keep the sources with a due view; a source with none is re-queued or deferred.
                now = monotonic()
                stopping = stop_after_batch or not self._accepting  # shutting down: ignore batching windows
                candidates: dict[str, tuple[_PendingSourceWork, set[str]]] = {}
                for source_id in queued_source_ids:
                    work = self._pending_by_source.get(source_id)
                    if work is None:
                        continue
                    due = set(work.view_update_counts) if stopping else self._due_views_locked(work, now)
                    if work.view_update_counts and not due:
                        if self.timing_mode is MaintenanceTimingMode.ADAPTIVE and self._maintain_views(work):
                            self._queue.put(source_id)  # still inside its window
                        else:
                            # Only deferred views are left: the source is no longer runnable.
                            work.queued = False
                            self._pending_jobs -= work.counted_job_count
                            work.counted_job_count = 0
                            self._condition.notify_all()
                        continue
                    candidates[source_id] = (work, due)

                # A round runs one view (see _next_view_locked); shutdown and a forced flush run all due views.
                if stopping:
                    selected = dict.fromkeys(candidates)
                elif candidates:
                    source_id, view_id = self._next_view_locked(candidates)
                    selected = {source_id: view_id}
                else:
                    selected = {}
                works_by_source: dict[str, _PendingSourceWork] = {}
                due_views_by_source: dict[str, set[str]] = {}
                single_view_by_source: dict[str, str | None] = {}
                for source_id, (work, due) in candidates.items():
                    if source_id not in selected:
                        self._queue.put(source_id)  # next round
                        continue
                    del self._pending_by_source[source_id]
                    work.queued = False
                    works_by_source[source_id] = work
                    due_views_by_source[source_id] = due
                    if not (stopping or work.force_refresh):
                        single_view_by_source[source_id] = selected[source_id]

            served_priority_generations: dict[str, int] = {}
            while works_by_source:
                source_id, source_work, matched_priorities = self._pop_next_source_work(
                    works_by_source
                )
                served_priority_generations.update(matched_priorities)
                affected_views = set(source_work.view_update_counts)
                priority_view_ids = affected_views.intersection(matched_priorities)
                # Views the policy decided to maintain in the background.
                scheduled_view_ids = (
                    set() if self.timing_mode is MaintenanceTimingMode.COST_FIRST
                    else self._maintain_views(source_work)
                )
                if priority_view_ids and self.timing_mode is MaintenanceTimingMode.COST_FIRST:
                    # A query refreshes only the views it waits for, not other views of the source.
                    proactive_view_ids: set[str] = set()
                    waiting_view_ids: set[str] = set()
                else:
                    proactive_view_ids = (affected_views & due_views_by_source[source_id]) - priority_view_ids
                    if source_id in single_view_by_source:
                        # One view per round: the views a query waits for, else the selected view.
                        proactive_view_ids = (
                            set() if priority_view_ids
                            else proactive_view_ids & {single_view_by_source[source_id]}
                        )
                    waiting_view_ids = scheduled_view_ids - priority_view_ids - proactive_view_ids
                debt_view_ids = affected_views - priority_view_ids - proactive_view_ids - waiting_view_ids
                # A query causes the refresh of a deferred view; a scheduled view only runs earlier.
                forced_view_ids = priority_view_ids - scheduled_view_ids
                expedited_view_ids = priority_view_ids & scheduled_view_ids
                batches = [
                    (forced_view_ids, {"force_refresh": True, "decided": False, "query_caused": True}),
                    (expedited_view_ids, {"force_refresh": False, "decided": True, "query_caused": False}),
                    (proactive_view_ids, {
                        "force_refresh": source_work.force_refresh, "decided": True, "query_caused": False,
                    }),
                ]
                reported = False
                for target_view_ids, flags in batches:
                    if target_view_ids:
                        self._execute_batch(
                            source_work, target_view_ids=target_view_ids,
                            record_source_updates=not reported, **flags,
                        )
                        reported = True
                if not affected_views:
                    # A change without dependent views still produces an outcome.
                    self._execute_batch(
                        source_work, target_view_ids=(), force_refresh=False, decided=True,
                        query_caused=False, record_source_updates=True,
                    )
                if debt_view_ids:
                    self._redefer_view_work(source_work, self._counts_for(source_work, debt_view_ids))
                if waiting_view_ids:
                    # Re-queue before releasing this batch's job count, so a flush never sees an idle worker.
                    self._redefer_view_work(
                        source_work, self._counts_for(source_work, waiting_view_ids), runnable=True,
                    )
                with self._condition:
                    self._pending_jobs -= source_work.counted_job_count
                    self._condition.notify_all()
                del works_by_source[source_id]

            # Clear the priority requests that were served and not renewed during this round.
            with self._condition:
                for view_id, generation in served_priority_generations.items():
                    if self._priority_views.get(view_id) == generation:
                        del self._priority_views[view_id]
                        self._priority_requested_at.pop(view_id, None)
            for _ in queued_source_ids:
                self._queue.task_done()

            if stop_after_batch:
                return

    @staticmethod
    def _counts_for(work: _PendingSourceWork, view_ids: Collection[str]) -> dict[str, int]:
        return {view_id: work.view_update_counts[view_id] for view_id in view_ids}

    def _wait_for_due_work(self) -> None:
        """Wait until some queued view is due (adaptive mode).

        Each view's batching window starts at its oldest unmaintained update; a query waiting for the view
        or a forced flush ends it early.
        """
        with self._condition:
            while True:
                queued = [work for work in self._pending_by_source.values() if work.queued]
                if not queued or not self._accepting:  # shutting down: no waiting
                    return
                now = monotonic()
                if any(
                    not work.view_update_counts
                    or not self._maintain_views(work)   # only deferred views: nothing to wait for
                    or self._due_views_locked(work, now)
                    for work in queued
                ):
                    return
                next_deadline = min(
                    self._view_deadline_locked(work, view_id)
                    for work in queued
                    for view_id in self._maintain_views(work)
                )
                self._condition.wait(timeout=max(0.0, next_deadline - now))

    @staticmethod
    def _maintain_views(work: _PendingSourceWork) -> set[str]:
        """Pending views the policy decided to maintain."""
        return {view_id for view_id in work.view_update_counts if work.view_maintain.get(view_id, False)}

    def _due_views_locked(self, work: _PendingSourceWork, now: float) -> set[str]:
        """Views of ``work`` to run now: awaited by a query, forced, or decided and past their window."""
        views = set(work.view_update_counts)
        if work.force_refresh:
            return views
        due = {view_id for view_id in views if view_id in self._priority_views}
        if self.timing_mode is MaintenanceTimingMode.COST_FIRST:
            return due
        maintain = self._maintain_views(work)
        if self.timing_mode is MaintenanceTimingMode.ADAPTIVE:
            maintain = {view_id for view_id in maintain if now >= self._view_deadline_locked(work, view_id)}
        return due | maintain

    def _view_deadline_locked(self, work: _PendingSourceWork, view_id: str) -> float:
        started = work.view_first_pending_at.get(view_id, work.first_enqueued_at)
        return started + self._view_window_secs_locked(view_id)

    def _view_window_secs_locked(self, view_id: str) -> float:
        """Batching window in seconds: ``batching_latency_multiplier`` times the view's mean refresh latency.

        It is ``scheduling_delay_secs`` before the first refresh, and never above ``max_batching_delay_secs``.
        """
        total, count = self._view_latency.get(view_id, (0.0, 0))
        if not count:
            return min(self.scheduling_delay_secs, self.max_batching_delay_secs)
        return min(self.batching_latency_multiplier * total / count, self.max_batching_delay_secs)

    def _next_view_locked(
        self,
        candidates: dict[str, tuple[_PendingSourceWork, set[str]]],
    ) -> tuple[str, str | None]:
        """The (source, view) to run next among due work; the view is None for a change without views.

        Order: changes without dependent views, then the view a query has waited for longest, then the view
        with the oldest unmaintained update.
        """
        best: tuple[tuple, str, str | None] | None = None
        for source_id, (work, due) in candidates.items():
            options: list[tuple[tuple, str | None]] = []
            if not work.view_update_counts:
                options.append(((0, work.first_enqueued_at, ""), None))
            for view_id in due:
                generation = self._priority_views.get(view_id)
                pending_since = work.view_first_pending_at.get(view_id, work.first_enqueued_at)
                rank = (1, float(generation), view_id) if generation is not None else (2, pending_since, view_id)
                options.append((rank, view_id))
            for rank, view_id in options:
                if best is None or rank < best[0]:
                    best = (rank, source_id, view_id)
        assert best is not None, "a candidate source always has a change or a due view"
        return best[1], best[2]

    def _pop_next_source_work(
        self,
        works_by_source: dict[str, _PendingSourceWork],
    ) -> tuple[str, _PendingSourceWork, dict[str, int]]:
        """Return a source with a view a query waits for (and those views' priorities), else the first one."""
        with self._condition:
            priority_views = dict(self._priority_views)

        for source_id, work in works_by_source.items():
            affected_views = set(work.view_update_counts)
            matched = {
                view_id: priority_views[view_id]
                for view_id in affected_views & priority_views.keys()
            }
            if matched:
                return source_id, work, matched

        source_id = next(iter(works_by_source))
        return source_id, works_by_source[source_id], {}

    def _execute_batch(
        self,
        source_work: _PendingSourceWork,
        *,
        target_view_ids: Collection[str],
        force_refresh: bool,
        decided: bool,
        query_caused: bool,
        record_source_updates: bool,
    ) -> None:
        """Maintain ``target_view_ids`` of one source's pending work and record the outcome and metrics.

        ``decided`` means the policy chose to maintain these views, ``force_refresh`` refreshes them even if
        it deferred them, and ``query_caused`` labels the batch ``query_reuse`` in the metrics.
        """
        target_view_ids = set(target_view_ids)
        view_update_counts = {
            view_id: update_count
            for view_id, update_count in source_work.view_update_counts.items()
            if view_id in target_view_ids
        }
        with self._condition:
            self._running_view_ids |= target_view_ids
        demand_triggered = query_caused
        effective_force_refresh = force_refresh
        public_job = BackgroundMaintenanceJob(
            job_id=source_work.job_ids[0],
            source_id=source_work.source_id,
            view_ids=tuple(sorted(view_update_counts)),
            update_count=max(view_update_counts.values(), default=len(source_work.job_ids)),
            coalesced_job_ids=tuple(source_work.job_ids),
        )
        execution_started_at = monotonic()
        metric_update_count = (
            source_work.unreported_update_count if record_source_updates else 0
        )
        if record_source_updates:
            source_work.unreported_update_count = 0
        queue_latency_secs = max(
            0.0,
            execution_started_at - source_work.first_enqueued_at,
        )
        try:
            results = tuple(
                self.manager.maintain_source(
                    source_work.source,
                    target_view_ids=target_view_ids,
                    force_refresh=effective_force_refresh,
                    decided=decided,
                    # Updates covered: those that need the filter, at least 1.
                    update_counts_by_view={
                        view_id: max(source_work.view_evaluated_update_counts.get(view_id, 0), 1)
                        for view_id in view_update_counts
                    },
                    # Time of the oldest unmaintained update per view, from which staleness is measured.
                    pending_since_by_view={
                        view_id: source_work.view_first_pending_at.get(view_id, source_work.first_enqueued_at)
                        for view_id in view_update_counts
                    },
                )
            )
            outcome = BackgroundMaintenanceOutcome(job=public_job, results=results)
        except BaseException as exc:  # the thread keeps running; the outcome carries the error
            outcome = BackgroundMaintenanceOutcome(job=public_job, error=exc)

        # Priority requests made up to here are served by the completion below; later ones are kept.
        with self._condition:
            served_generations = {
                view_id: self._priority_views[view_id]
                for view_id in target_view_ids
                if view_id in self._priority_views
            }
        results_by_view = {result.view.view_id: result for result in outcome.results}
        deferred_view_update_counts: dict[str, int] = {}
        for view_id, update_count in view_update_counts.items():
            completion_error = outcome.error
            result = results_by_view.get(view_id)
            if completion_error is None and result is None:
                completion_error = RuntimeError("Maintenance produced no result for the affected view.")
            changed_noop = (
                completion_error is None
                and result is not None
                and not result.refreshed
                and result.previous_source_versions != result.current_source_versions
            )
            if changed_noop and not effective_force_refresh:
                # The view changed but was not refreshed: keep its updates pending and defer it.
                deferred_view_update_counts[view_id] = update_count
                continue
            if changed_noop:
                completion_error = RuntimeError(
                    "Forced maintenance declined a changed source; the MV remains stale."
                )
            for _ in range(update_count):
                self.manager.view_access_coordinator.mark_updates_completed(
                    {view_id},
                    error=completion_error,
                )
        if deferred_view_update_counts:
            self._redefer_view_work(source_work, deferred_view_update_counts)
        completed_at = monotonic()
        with self._condition:
            query_wait_latency_secs = (
                max(
                    completed_at - self._priority_requested_at[view_id]
                    for view_id in target_view_ids
                    if view_id in self._priority_requested_at
                )
                if demand_triggered
                and any(view_id in self._priority_requested_at for view_id in target_view_ids)
                else 0.0
            )
        # Metrics cover batches that ran the filter or failed, not refreshes without an LLM call.
        llm_refreshes = sum(result.refreshed and result.rows_written > 0 for result in outcome.results)
        if llm_refreshes or outcome.error is not None:
            self.metrics.record(
                BackgroundMaintenanceMetric(
                    batch_id=public_job.job_id,
                    source_id=public_job.source_id,
                    view_ids=public_job.view_ids,
                    update_count=metric_update_count,
                    queue_latency_secs=queue_latency_secs,
                    execution_latency_secs=max(0.0, completed_at - execution_started_at),
                    query_wait_latency_secs=query_wait_latency_secs,
                    maintenance_cost_usd=sum(result.cost_usd for result in outcome.results),
                    refreshed_view_count=llm_refreshes,
                    priority_requested=demand_triggered,
                    trigger="query_reuse" if demand_triggered else "source_update",
                    succeeded=outcome.succeeded,
                    error_type=type(outcome.error).__name__ if outcome.error is not None else None,
                )
            )
        with self._condition:
            self._running_view_ids -= target_view_ids
            for result in outcome.results:
                # Batching windows use the latency of refreshes that ran the filter only.
                if result.refreshed and result.rows_written > 0:
                    total, count = self._view_latency.get(result.view.view_id, (0.0, 0))
                    self._view_latency[result.view.view_id] = (total + result.latency_secs, count + 1)
            self.outcomes.append(outcome)
            for view_id, generation in served_generations.items():
                if view_id in deferred_view_update_counts:
                    continue
                if self._priority_views.get(view_id) == generation:
                    del self._priority_views[view_id]
                    self._priority_requested_at.pop(view_id, None)
            self._condition.notify_all()

    def _redefer_view_work(
        self,
        source_work: _PendingSourceWork,
        view_update_counts: dict[str, int],
        *,
        runnable: bool = False,
    ) -> None:
        """Merge the work of these views back into the source's pending work.

        The work is deferred unless a query waits for one of the views or ``runnable=True``, which queues it
        again with its original window start.
        """
        with self._condition:
            existing = self._pending_by_source.get(source_work.source_id)
            if existing is None:
                existing = _PendingSourceWork(
                    source=source_work.source,
                    source_id=source_work.source_id,
                    view_update_counts={},
                    job_ids=[],
                    unreported_update_count=0,
                    counted_job_count=0,
                    first_enqueued_at=source_work.first_enqueued_at,
                    last_enqueued_at=source_work.last_enqueued_at,
                )
                self._pending_by_source[source_work.source_id] = existing
            else:
                existing.source = source_work.source
                existing.first_enqueued_at = min(
                    existing.first_enqueued_at,
                    source_work.first_enqueued_at,
                )
                existing.last_enqueued_at = max(
                    existing.last_enqueued_at,
                    source_work.last_enqueued_at,
                )
            existing.job_ids.extend(source_work.job_ids)
            existing.unreported_update_count += source_work.unreported_update_count
            for view_id in view_update_counts:
                if view_id in source_work.view_evaluated_update_counts:
                    existing.view_evaluated_update_counts[view_id] = (
                        existing.view_evaluated_update_counts.get(view_id, 0)
                        + source_work.view_evaluated_update_counts[view_id]
                    )
            for view_id, update_count in view_update_counts.items():
                had_pending = view_id in existing.view_update_counts
                existing.view_update_counts[view_id] = (
                    existing.view_update_counts.get(view_id, 0) + update_count
                )
                source_decision = (
                    None if view_id in source_work.view_free_sync
                    else source_work.view_maintain.get(view_id, False)
                )
                self._merge_view_decision(existing, view_id, source_decision, had_pending=had_pending)
                started = source_work.view_first_pending_at.get(view_id, source_work.first_enqueued_at)
                existing.view_first_pending_at[view_id] = min(
                    existing.view_first_pending_at.get(view_id, started), started,
                )
            if runnable and existing.queued:
                # Already queued and counted: count the merged-in jobs too.
                added = len(source_work.job_ids)
                self._pending_jobs += added
                existing.counted_job_count += added
            # A query may have started waiting for these views while their work was being executed.
            if runnable or self._priority_views.keys() & view_update_counts.keys():
                self._enqueue_source_locked(existing)
                self._condition.notify_all()
            # Otherwise the work stays deferred and is not counted in _pending_jobs.
