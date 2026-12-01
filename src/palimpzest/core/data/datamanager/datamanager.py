from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class SourceChange:
    """What one change notification covers: rows inserted, rows deleted, and the columns that updates wrote."""

    inserted: bool = False
    deleted: bool = False
    updated_columns: frozenset[str] = frozenset()

    def merge(self, other: SourceChange) -> SourceChange:
        return SourceChange(
            inserted=self.inserted or other.inserted,
            deleted=self.deleted or other.deleted,
            updated_columns=self.updated_columns | other.updated_columns,
        )


class MaintenanceEngine(Protocol):
    """The interface a DataManager needs from the view maintenance runtime."""

    def register_source(self, source: DataManager) -> None: ...

    def notify_source_changed(self, source: DataManager) -> Any: ...



class DataManager(ABC):
    """Base class of mutable data sources: a uniform interface to read and modify data, which reports every
    change to the view maintenance runtime. ``id`` is the id of the root dataset the source provides."""

    def __init__(
        self,
        id: str,
        schema: type[BaseModel] | list[dict] | None = None,
        mv_engine: MaintenanceEngine | None = None,
        source_key: str | None = None,
    ):
        if source_key is not None and (not isinstance(source_key, str) or not source_key.strip()):
            raise ValueError("source_key must be a non-empty string when provided.")
        self._id = id
        self._schema = schema
        self._mv_engine = mv_engine
        self._source_key = source_key
        self._batch_depth = 0
        self._batch_changed = False
        # ``last_change`` is what the notification being delivered covers (None: unknown).
        self._pending_change: SourceChange | None = None
        self.last_change: SourceChange | None = None
        if mv_engine is not None:
            mv_engine.register_source(self)

    @contextmanager
    def batch_changes(self) -> Iterator[None]:
        """Coalesce the mutations of this block into one change notification. Blocks may nest; the outermost
        one notifies, also when the block raises after changing data."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0 and self._batch_changed:
                self._batch_changed = False
                self._send_change_notification()

    def _notify_changed(self, change: SourceChange | None = None) -> None:
        """Report one data change, deferred inside a batch. ``change=None`` makes the notification unknown."""
        if self._batch_changed:
            # A later change of the same batch: merge; unknown stays unknown.
            pending = self._pending_change
            self._pending_change = None if pending is None or change is None else pending.merge(change)
        else:
            # The first change of a batch, or an unbatched change.
            self._pending_change = change
        if self._batch_depth:
            self._batch_changed = True
            return
        self._send_change_notification()

    def _send_change_notification(self) -> None:
        self.last_change, self._pending_change = self._pending_change, None
        if self._mv_engine is not None:
            self._mv_engine.notify_source_changed(self)

    def insert(self, **kwargs):
        """Insert data."""
        return self._insert(**kwargs)

    def delete(self, **kwargs):
        """Delete data."""
        return self._delete(**kwargs)

    def update(self, **kwargs):
        """Update data."""
        return self._update(**kwargs)

    def get_data(self, **kwargs):
        """Return the current data."""
        return self._get_data(**kwargs)

    def update_mv_engine(self, mv_engine: MaintenanceEngine | None) -> None:
        self._mv_engine = mv_engine
        if mv_engine is not None:
            mv_engine.register_source(self)

    @property
    def id(self):
        return self._id

    @property
    def schema(self):
        return self._schema

    @property
    def source_key(self) -> str | None:
        """The field that identifies the rows of this source."""
        return self._source_key

    @abstractmethod
    def _insert(self, **kwargs):
        """Insert data."""
        raise NotImplementedError("The _insert method must be implemented in the subclass.")

    @abstractmethod
    def _delete(self, **kwargs):
        """Delete data."""
        raise NotImplementedError("The _delete method must be implemented in the subclass.")

    @abstractmethod
    def _update(self, **kwargs):
        """Update data."""
        raise NotImplementedError("The _update method must be implemented in the subclass.")

    @abstractmethod
    def _get_data(self, **kwargs):
        """Return the current data."""
        raise NotImplementedError("The _get_data method must be implemented in the subclass.")
