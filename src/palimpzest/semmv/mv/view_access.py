"""In-process coordination between queries that read views and maintenance that writes them."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition
from time import perf_counter
from typing import Callable, Collection, Iterator


@dataclass
class _ViewState:
    readers: int = 0
    writer: bool = False
    waiting_writers: int = 0
    pending_updates: int = 0
    maintenance_error: BaseException | None = None


@dataclass(frozen=True)
class QueryBlockStats:
    """Counts of view read acquisitions by queries, and the time they waited for maintenance.

    ``blocked_acquisitions`` are the reads that waited for a pending update or a writer, and ``blocked_secs``
    is their total wait; ``stale_read_acquisitions`` are the reads that arrived while an update was pending.
    """

    blocked_acquisitions: int = 0
    blocked_secs: float = 0.0
    read_acquisitions: int = 0
    stale_read_acquisitions: int = 0


class ViewMaintenanceUnavailableError(RuntimeError):
    """Raised to a query when the view it reads is stale because its maintenance failed."""


class ViewAccessCoordinator:
    """Per-view reader/writer lock with writer preference.

    A reader also waits until every pending update of the view has been completed, so queries never read a
    stale view.
    """

    def __init__(self) -> None:
        self._condition = Condition()
        self._states: dict[str, _ViewState] = {}
        self._query_wait_callback: Callable[[Collection[str]], None] | None = None
        self._blocked_acquisitions = 0
        self._blocked_secs = 0.0
        self._read_acquisitions = 0
        self._stale_read_acquisitions = 0

    def query_block_stats(self) -> QueryBlockStats:
        with self._condition:
            return QueryBlockStats(
                self._blocked_acquisitions,
                self._blocked_secs,
                self._read_acquisitions,
                self._stale_read_acquisitions,
            )

    def reset_query_block_stats(self) -> None:
        with self._condition:
            self._blocked_acquisitions = 0
            self._blocked_secs = 0.0
            self._read_acquisitions = 0
            self._stale_read_acquisitions = 0

    def set_query_wait_callback(
        self,
        callback: Callable[[Collection[str]], None] | None,
    ) -> None:
        """Set the callback invoked with the view IDs a query waits for; it runs under the lock and must not block."""
        with self._condition:
            self._query_wait_callback = callback

    def mark_updates_pending(self, view_ids: set[str] | list[str] | tuple[str, ...]) -> None:
        """Add one pending update to each view and clear its maintenance error; readers wait until it completes."""
        with self._condition:
            for view_id in set(view_ids):
                state = self._states.setdefault(view_id, _ViewState())
                state.pending_updates += 1
                state.maintenance_error = None
            self._condition.notify_all()

    def mark_updates_completed(
        self,
        view_ids: set[str] | list[str] | tuple[str, ...],
        *,
        error: BaseException | None = None,
    ) -> None:
        """Complete one pending update of each view and wake readers; ``error`` marks the view as failed."""
        with self._condition:
            for view_id in set(view_ids):
                state = self._states.setdefault(view_id, _ViewState())
                if state.pending_updates < 1:
                    raise RuntimeError(f"View {view_id!r} has no pending update to complete.")
                state.pending_updates -= 1
                if error is not None:
                    state.maintenance_error = error
                elif state.pending_updates == 0:
                    state.maintenance_error = None
            self._condition.notify_all()

    @contextmanager
    def query_access(self, view_ids: set[str] | list[str] | tuple[str, ...]) -> Iterator[None]:
        """Hold read access to every view a query plan uses, acquired in sorted order."""
        ordered_ids = sorted(set(view_ids))
        acquired: list[str] = []
        try:
            for view_id in ordered_ids:
                self._acquire_read(view_id)
                acquired.append(view_id)
            yield
        finally:
            for view_id in reversed(acquired):
                self._release_read(view_id)

    @contextmanager
    def maintenance_access(self, view_id: str) -> Iterator[None]:
        """Hold exclusive access to one view while it is maintained."""
        self._acquire_write(view_id)
        try:
            yield
        finally:
            self._release_write(view_id)

    def _acquire_read(self, view_id: str) -> None:
        with self._condition:
            state = self._states.setdefault(view_id, _ViewState())
            self._read_acquisitions += 1
            if state.pending_updates:
                self._stale_read_acquisitions += 1
            blocked_at = None
            while state.writer or state.waiting_writers or state.pending_updates:
                if blocked_at is None:
                    blocked_at = perf_counter()
                if state.pending_updates and self._query_wait_callback is not None:
                    self._query_wait_callback({view_id})
                self._condition.wait()
            if blocked_at is not None:
                self._blocked_acquisitions += 1
                self._blocked_secs += perf_counter() - blocked_at
            if state.maintenance_error is not None:
                raise ViewMaintenanceUnavailableError(
                    f"Materialized view {view_id!r} is stale because maintenance failed."
                ) from state.maintenance_error
            state.readers += 1

    def _release_read(self, view_id: str) -> None:
        with self._condition:
            state = self._states[view_id]
            state.readers -= 1
            self._condition.notify_all()

    def _acquire_write(self, view_id: str) -> None:
        with self._condition:
            state = self._states.setdefault(view_id, _ViewState())
            state.waiting_writers += 1
            try:
                while state.writer or state.readers:
                    self._condition.wait()
                state.writer = True
            finally:
                state.waiting_writers -= 1

    def _release_write(self, view_id: str) -> None:
        with self._condition:
            state = self._states[view_id]
            state.writer = False
            self._condition.notify_all()
