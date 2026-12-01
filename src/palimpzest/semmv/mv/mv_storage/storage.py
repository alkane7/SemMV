"""Persist materialized-view headers and result rows in SQLite."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Mapping
from dataclasses import replace
from math import isfinite
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from palimpzest.core.data.dataset import Dataset
from palimpzest.query.processor.config import QueryProcessorConfig
from palimpzest.semmv.mv.dataset import MaterializedViewDataset
from palimpzest.semmv.mv.mv_storage.models import (
    MaterializedViewMetadata,
)
from palimpzest.semmv.versioning import canonical_json
from palimpzest.utils.hash_helpers import hash_for_id


class MVStorageEngine:
    """SQLite registry and row store for materialized views."""

    def __init__(self, path: str | Path = "./mv_storage") -> None:
        storage_path = Path(path).expanduser().resolve()
        if storage_path.suffix in {".db", ".sqlite", ".sqlite3"}:
            self.db_path = storage_path
            self.path = storage_path.parent
        else:
            self.path = storage_path
            self.db_path = storage_path / "views.sqlite3"
        self.path.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS view_headers (
                    view_id TEXT PRIMARY KEY,
                    query_id TEXT NOT NULL,
                    view_name TEXT NOT NULL,
                    view_version TEXT NOT NULL,
                    source_versions_json TEXT NOT NULL,
                    source_keys_json TEXT NOT NULL DEFAULT '{}',
                    output_schema_fingerprint TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    readable INTEGER NOT NULL DEFAULT 1 CHECK (readable IN (0, 1)),
                    materialization TEXT NOT NULL DEFAULT 'full_output',
                    decision_field TEXT,
                    filter_node_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_view_headers_query
                ON view_headers(query_id, readable);

                CREATE TABLE IF NOT EXISTS view_sources (
                    view_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    PRIMARY KEY (view_id, source_id),
                    FOREIGN KEY (view_id) REFERENCES view_headers(view_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_view_sources_source
                ON view_sources(source_id);

                CREATE TABLE IF NOT EXISTS materialized_view_rows (
                    view_id TEXT NOT NULL,
                    row_index INTEGER NOT NULL,
                    source_id TEXT,
                    source_key TEXT,
                    row_json TEXT NOT NULL,
                    PRIMARY KEY (view_id, row_index),
                    FOREIGN KEY (view_id) REFERENCES view_headers(view_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS view_workload_windows (
                    view_id TEXT NOT NULL,
                    window_id INTEGER NOT NULL CHECK (window_id >= 0),
                    reuse_count INTEGER NOT NULL DEFAULT 0 CHECK (reuse_count >= 0),
                    update_count INTEGER NOT NULL DEFAULT 0 CHECK (update_count >= 0),
                    maintenance_count INTEGER NOT NULL DEFAULT 0 CHECK (maintenance_count >= 0),
                    reuse_saving_usd REAL NOT NULL DEFAULT 0 CHECK (reuse_saving_usd >= 0),
                    maintenance_cost_usd REAL NOT NULL DEFAULT 0 CHECK (maintenance_cost_usd >= 0),
                    reexecution_cost_usd REAL NOT NULL DEFAULT 0 CHECK (reexecution_cost_usd >= 0),
                    reuse_cost_usd REAL NOT NULL DEFAULT 0 CHECK (reuse_cost_usd >= 0),
                    PRIMARY KEY (view_id, window_id),
                    FOREIGN KEY (view_id) REFERENCES view_headers(view_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS view_reuse_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    view_id TEXT NOT NULL,
                    window_id INTEGER NOT NULL CHECK (window_id >= 0),
                    query_execution_id TEXT,
                    reexecution_cost_usd REAL NOT NULL CHECK (reexecution_cost_usd >= 0),
                    reuse_cost_usd REAL NOT NULL CHECK (reuse_cost_usd >= 0),
                    relation TEXT,
                    strategy TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (view_id) REFERENCES view_headers(view_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_view_reuse_events_history
                ON view_reuse_events(view_id, window_id, event_id);

                CREATE TABLE IF NOT EXISTS view_maintenance_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    view_id TEXT NOT NULL,
                    window_id INTEGER NOT NULL CHECK (window_id >= 0),
                    action TEXT NOT NULL,
                    updates_covered INTEGER NOT NULL CHECK (updates_covered > 0),
                    cost_usd REAL NOT NULL CHECK (cost_usd >= 0),
                    latency_secs REAL NOT NULL CHECK (latency_secs >= 0),
                    rows_written INTEGER NOT NULL CHECK (rows_written >= 0),
                    reason TEXT NOT NULL,
                    FOREIGN KEY (view_id) REFERENCES view_headers(view_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_view_maintenance_events_history
                ON view_maintenance_events(view_id, window_id, event_id);
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_mv_rows_source_key "
                "ON materialized_view_rows(view_id, source_id, source_key)"
            )

    def save_annotated_view(
        self,
        metadata: MaterializedViewMetadata,
        query: Dataset,
        *,
        source_rows: list[dict[str, Any]],
        query_config: QueryProcessorConfig | None = None,
        decisions: Mapping[str, bool] | None = None,
    ) -> MaterializedViewMetadata:
        """Run a Source -> Filter query and store every source row with its decision.

        ``source_rows`` must be the complete input of ``query``, in source order. ``decisions`` (source key ->
        decision, covering exactly ``source_rows``), when given, are stored instead of executing the filter.
        """
        if not metadata.is_annotated:
            raise ValueError("save_annotated_view requires annotated view metadata.")
        if self.get_view(metadata.view_id) is not None:
            raise ValueError(f"Materialized view already exists: {metadata.view_id!r}.")
        if not isinstance(query, Dataset):
            raise TypeError("query must be a Dataset.")
        (_, key_field), = metadata.source_keys.items()
        source_keys = self._annotated_source_keys(metadata, source_rows)
        if decisions is not None:
            given = {str(key): bool(value) for key, value in decisions.items()}
            if set(given) != set(source_keys):
                raise ValueError(
                    "Given decisions do not cover exactly the source rows: "
                    f"{len(set(source_keys) - set(given))} missing, {len(set(given) - set(source_keys))} unknown."
                )
            return self._persist_records(
                metadata, self._annotated_records(metadata, source_rows, given), create=True
            )

        config = query_config or QueryProcessorConfig(progress=False, verbose=False)
        result = query.run(config)
        kept_keys = {str(record[key_field]) for record in result.to_df().to_dict(orient="records")}
        unknown = kept_keys - set(source_keys)
        if unknown:
            raise ValueError(f"Filter output contains keys absent from the source rows: {sorted(unknown)[:5]}.")
        decisions = {key: key in kept_keys for key in source_keys}
        return self._persist_records(metadata, self._annotated_records(metadata, source_rows, decisions), create=True)

    def replace_annotated_rows(
        self,
        metadata: MaterializedViewMetadata,
        *,
        source_rows: list[dict[str, Any]],
        decisions: dict[str, bool],
        expected_view_version: str,
    ) -> MaterializedViewMetadata:
        """Atomically replace the rows of an annotated view with the whole current table.

        ``source_rows`` is the complete current source, in source order, and ``decisions`` must map every one of
        their keys to its filter decision.
        """
        if not metadata.is_annotated:
            raise ValueError("replace_annotated_rows requires annotated view metadata.")
        current = self.get_view(metadata.view_id)
        if current is None:
            raise KeyError(f"Unknown materialized view: {metadata.view_id!r}.")
        if metadata.query_id != current.query_id:
            raise ValueError("query_id cannot change when updating a materialized view.")
        if current.view_version != expected_view_version:
            raise ValueError(
                "Materialized view version conflict; "
                f"expected {expected_view_version!r}, found {current.view_version!r}."
            )
        records = self._annotated_records(metadata, source_rows, decisions)
        return self._persist_records(metadata, records, create=False)

    def apply_annotated_delta(
        self,
        metadata: MaterializedViewMetadata,
        *,
        changed_rows: list[dict[str, Any]],
        decisions: dict[str, bool],
        deleted_keys: Collection[str],
        expected_view_version: str,
        content_only_rows: list[dict[str, Any]] = (),
    ) -> MaterializedViewMetadata:
        """Write only what changed in an annotated view, atomically.

        A changed row that is already stored is updated in place, and any other changed row is appended in the
        given order. ``content_only_rows`` get new contents and keep their stored decision; rows of
        ``deleted_keys`` are removed.
        """
        if not metadata.is_annotated:
            raise ValueError("apply_annotated_delta requires annotated view metadata.")
        (source_id, _), = metadata.source_keys.items()
        records = self._annotated_records(metadata, changed_rows, decisions)
        keys = self._annotated_source_keys(metadata, changed_rows)
        content_keys = self._annotated_source_keys(metadata, list(content_only_rows))
        if set(content_keys) & set(keys):
            raise ValueError("A row cannot be both re-evaluated and content-only.")
        decision_field = metadata.decision_field
        deleted = sorted({str(key) for key in deleted_keys})
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT view_version, query_id, row_count FROM view_headers WHERE view_id = ?",
                (metadata.view_id,),
            ).fetchone()
            if current is None:
                raise KeyError(f"Unknown materialized view: {metadata.view_id!r}.")
            if current[0] != expected_view_version:
                raise ValueError(
                    f"Materialized view version conflict; expected {expected_view_version!r}, found {current[0]!r}."
                )
            if current[1] != metadata.query_id:
                raise ValueError("query_id cannot change when updating a materialized view.")

            removed = 0
            for key in deleted:
                removed += connection.execute(
                    "DELETE FROM materialized_view_rows WHERE view_id = ? AND source_id = ? AND source_key = ?",
                    (metadata.view_id, source_id, key),
                ).rowcount
            content_records = []
            for key, row in zip(content_keys, content_only_rows):
                stored_row = connection.execute(
                    "SELECT row_json FROM materialized_view_rows "
                    "WHERE view_id = ? AND source_id = ? AND source_key = ?",
                    (metadata.view_id, source_id, key),
                ).fetchone()
                if stored_row is None:
                    raise ValueError(f"Content-only row {key!r} is not stored in the view.")
                record = {**row, decision_field: bool(json.loads(stored_row[0])[decision_field])}
                connection.execute(
                    "UPDATE materialized_view_rows SET row_json = ? "
                    "WHERE view_id = ? AND source_id = ? AND source_key = ?",
                    (canonical_json(record), metadata.view_id, source_id, key),
                )
                content_records.append(record)
            appended: list[tuple[str, dict[str, Any]]] = []
            for key, record in zip(keys, records):
                updated = connection.execute(
                    "UPDATE materialized_view_rows SET row_json = ? "
                    "WHERE view_id = ? AND source_id = ? AND source_key = ?",
                    (canonical_json(record), metadata.view_id, source_id, key),
                ).rowcount
                if not updated:
                    appended.append((key, record))
            next_index = connection.execute(
                "SELECT COALESCE(MAX(row_index), -1) + 1 FROM materialized_view_rows WHERE view_id = ?",
                (metadata.view_id,),
            ).fetchone()[0]
            connection.executemany(
                "INSERT INTO materialized_view_rows (view_id, row_index, source_id, source_key, row_json) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (metadata.view_id, next_index + offset, source_id, key, canonical_json(record))
                    for offset, (key, record) in enumerate(appended)
                ],
            )
            stored = replace(
                metadata,
                view_version=hash_for_id(
                    canonical_json(
                        {
                            "view_id": metadata.view_id,
                            "previous_version": expected_view_version,
                            "source_versions": metadata.source_versions,
                            "changed": records,
                            "content_only": content_records,
                            "deleted": deleted,
                        }
                    )
                ),
                row_count=current[2] - removed + len(appended),
            )
            self._update_header(connection, stored)
        return stored

    @staticmethod
    def _annotated_source_keys(
        metadata: MaterializedViewMetadata,
        source_rows: list[dict[str, Any]],
    ) -> list[str]:
        (_, key_field), = metadata.source_keys.items()
        decision_field = metadata.decision_field
        source_keys: list[str] = []
        for row in source_rows:
            if key_field not in row or row[key_field] is None:
                raise ValueError(f"Source row is missing source key field {key_field!r}.")
            if decision_field in row:
                raise ValueError(f"Decision field {decision_field!r} collides with a source column.")
            source_keys.append(str(row[key_field]))
        if len(set(source_keys)) != len(source_keys):
            raise ValueError("Source rows contain duplicate source keys.")
        return source_keys

    @classmethod
    def _annotated_records(
        cls,
        metadata: MaterializedViewMetadata,
        source_rows: list[dict[str, Any]],
        decisions: dict[str, bool],
    ) -> list[dict[str, Any]]:
        """Every source row, in source order, with its Boolean decision."""
        source_keys = cls._annotated_source_keys(metadata, source_rows)
        missing = [key for key in source_keys if key not in decisions]
        if missing:
            raise ValueError(f"No decision for source keys: {missing[:5]}.")
        return [
            {**row, metadata.decision_field: bool(decisions[key])}
            for row, key in zip(source_rows, source_keys)
        ]

    def _persist_records(
        self,
        metadata: MaterializedViewMetadata,
        records: list[dict[str, Any]],
        *,
        create: bool,
    ) -> MaterializedViewMetadata:
        """Atomically write one header, its source index, and all of its rows."""
        stored = replace(
            metadata,
            view_version=self._compute_view_version(metadata, records),
            row_count=len(records),
        )
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            if create:
                self._insert_header(connection, stored)
            else:
                self._update_header(connection, stored)
            connection.execute("DELETE FROM view_sources WHERE view_id = ?", (stored.view_id,))
            connection.executemany(
                "INSERT INTO view_sources (view_id, source_id) VALUES (?, ?)",
                [(stored.view_id, source_id) for source_id in stored.source_ids],
            )
            connection.execute("DELETE FROM materialized_view_rows WHERE view_id = ?", (stored.view_id,))
            connection.executemany(
                "INSERT INTO materialized_view_rows "
                "(view_id, row_index, source_id, source_key, row_json) VALUES (?, ?, ?, ?, ?)",
                [
                    (stored.view_id, index, *self._row_source_identity(stored, record), canonical_json(record))
                    for index, record in enumerate(records)
                ],
            )
        return stored

    @staticmethod
    def _row_source_identity(
        metadata: MaterializedViewMetadata,
        record: dict[str, Any],
    ) -> tuple[str | None, str | None]:
        """Return the source id and source key of a record, or (None, None) if the view has no single keyed source."""
        if len(metadata.source_keys) != 1:
            return None, None
        source_id, key_field = next(iter(metadata.source_keys.items()))
        key_value = record.get(key_field)
        if key_value is None:
            return None, None
        return source_id, str(key_value)

    @staticmethod
    def _compute_view_version(metadata: MaterializedViewMetadata, records: list[dict[str, Any]]) -> str:
        return hash_for_id(
            canonical_json(
                {
                    "view_id": metadata.view_id,
                    "query_id": metadata.query_id,
                    "source_versions": metadata.source_versions,
                    "records": records,
                }
            )
        )

    @staticmethod
    def _header_values(metadata: MaterializedViewMetadata) -> tuple[Any, ...]:
        return (
            metadata.view_id,
            metadata.query_id,
            metadata.view_name,
            metadata.view_version,
            json.dumps(metadata.source_versions, sort_keys=True),
            json.dumps(metadata.source_keys, sort_keys=True),
            metadata.output_schema_fingerprint,
            metadata.row_count,
            int(metadata.readable),
            metadata.materialization,
            metadata.decision_field,
            metadata.filter_node_id,
        )

    def _insert_header(self, connection: sqlite3.Connection, metadata: MaterializedViewMetadata) -> None:
        connection.execute(
            """
            INSERT INTO view_headers (
                view_id, query_id, view_name, view_version,
                source_versions_json, source_keys_json, output_schema_fingerprint, row_count,
                readable, materialization, decision_field, filter_node_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self._header_values(metadata),
        )

    def _update_header(self, connection: sqlite3.Connection, metadata: MaterializedViewMetadata) -> None:
        values = self._header_values(metadata)
        connection.execute(
            """
            UPDATE view_headers SET
                query_id = ?, view_name = ?, view_version = ?,
                source_versions_json = ?, source_keys_json = ?, output_schema_fingerprint = ?,
                row_count = ?, readable = ?, materialization = ?, decision_field = ?,
                filter_node_id = ?
            WHERE view_id = ?
            """,
            (*values[1:], values[0]),
        )

    def get_view(self, view_id: str) -> MaterializedViewMetadata | None:
        return self._select_one("view_id = ?", (view_id,))

    def record_workload_event(
        self,
        view_id: str,
        *,
        window_id: int,
        reuse_delta: int = 0,
        update_delta: int = 0,
        maintenance_delta: int = 0,
        reuse_saving_usd_delta: float = 0.0,
        maintenance_cost_usd_delta: float = 0.0,
    ) -> None:
        """Atomically add reuse/update observations to one workload window."""
        if window_id < 0:
            raise ValueError("window_id must be non-negative.")
        if reuse_delta < 0 or update_delta < 0 or maintenance_delta < 0:
            raise ValueError("workload event deltas must be non-negative.")
        monetary_deltas = (reuse_saving_usd_delta, maintenance_cost_usd_delta)
        if any(not isinstance(value, (int, float)) or not isfinite(value) or value < 0.0 for value in monetary_deltas):
            raise ValueError("workload monetary deltas must be non-negative.")
        if reuse_delta == 0 and update_delta == 0 and maintenance_delta == 0 and not any(monetary_deltas):
            return
        with sqlite3.connect(self.db_path) as connection:
            if connection.execute("SELECT 1 FROM view_headers WHERE view_id = ?", (view_id,)).fetchone() is None:
                raise KeyError(f"Unknown materialized view: {view_id!r}.")
            connection.execute(
                """
                INSERT INTO view_workload_windows
                    (view_id, window_id, reuse_count, update_count, maintenance_count,
                     reuse_saving_usd, maintenance_cost_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(view_id, window_id) DO UPDATE SET
                    reuse_count = reuse_count + excluded.reuse_count,
                    update_count = update_count + excluded.update_count,
                    maintenance_count = maintenance_count + excluded.maintenance_count,
                    reuse_saving_usd = reuse_saving_usd + excluded.reuse_saving_usd,
                    maintenance_cost_usd = maintenance_cost_usd + excluded.maintenance_cost_usd
                """,
                (
                    view_id,
                    window_id,
                    reuse_delta,
                    update_delta,
                    maintenance_delta,
                    reuse_saving_usd_delta,
                    maintenance_cost_usd_delta,
                ),
            )

    def load_maintenance_count(self, view_id: str) -> int:
        """Return the view's maintenance count summed over all workload windows."""
        if self.get_view(view_id) is None:
            raise KeyError(f"Unknown materialized view: {view_id!r}.")
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT COALESCE(SUM(maintenance_count), 0) FROM view_workload_windows WHERE view_id = ?",
                (view_id,),
            ).fetchone()
        return int(row[0])

    def record_maintenance_event(
        self,
        view_id: str,
        *,
        window_id: int,
        action: str,
        updates_covered: int,
        cost_usd: float,
        latency_secs: float,
        rows_written: int,
        reason: str,
    ) -> int:
        """Persist one executed refresh and atomically update the totals of its workload window."""
        if window_id < 0:
            raise ValueError("window_id must be non-negative.")
        if not action:
            raise ValueError("action must be non-empty.")
        if (
            not isinstance(updates_covered, int)
            or isinstance(updates_covered, bool)
            or updates_covered < 1
        ):
            raise ValueError("updates_covered must be a positive integer.")
        if (
            not isinstance(rows_written, int)
            or isinstance(rows_written, bool)
            or rows_written < 0
        ):
            raise ValueError("rows_written must be a non-negative integer.")
        measurements = (cost_usd, latency_secs)
        if any(
            not isinstance(value, (int, float))
            or not isfinite(value)
            or value < 0.0
            for value in measurements
        ):
            raise ValueError("maintenance cost and latency must be finite and non-negative.")

        with sqlite3.connect(self.db_path) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM view_headers WHERE view_id = ?",
                    (view_id,),
                ).fetchone()
                is None
            ):
                raise KeyError(f"Unknown materialized view: {view_id!r}.")
            cursor = connection.execute(
                """
                INSERT INTO view_maintenance_events (
                    view_id, window_id, action, updates_covered,
                    cost_usd, latency_secs, rows_written, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    view_id,
                    window_id,
                    action,
                    updates_covered,
                    cost_usd,
                    latency_secs,
                    rows_written,
                    reason,
                ),
            )
            connection.execute(
                """
                INSERT INTO view_workload_windows
                    (view_id, window_id, maintenance_count, maintenance_cost_usd)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(view_id, window_id) DO UPDATE SET
                    maintenance_count = maintenance_count + 1,
                    maintenance_cost_usd = maintenance_cost_usd + excluded.maintenance_cost_usd
                """,
                (view_id, window_id, cost_usd),
            )
            return int(cursor.lastrowid)

    def load_maintenance_cost_per_update(
        self,
        view_id: str,
        *,
        before_window_id: int,
        window_limit: int,
    ) -> tuple[float, ...]:
        """Return the maintenance cost per covered update over the given windows, or () if no update was covered."""
        if before_window_id < 0 or window_limit < 0:
            raise ValueError("before_window_id and window_limit must be non-negative.")
        if self.get_view(view_id) is None:
            raise KeyError(f"Unknown materialized view: {view_id!r}.")
        first_window_id = max(before_window_id - window_limit, 0)
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0), COALESCE(SUM(updates_covered), 0)
                FROM view_maintenance_events
                WHERE view_id = ? AND window_id >= ? AND window_id < ?
                """,
                (view_id, first_window_id, before_window_id),
            ).fetchone()
        total_cost, total_updates = float(row[0]), int(row[1])
        return (total_cost / total_updates,) if total_updates else ()

    def record_reuse_event(
        self,
        view_id: str,
        *,
        window_id: int,
        reexecution_cost_usd: float,
        reuse_cost_usd: float,
        query_execution_id: str | None = None,
        relation: str | None = None,
        strategy: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Atomically persist one applied reuse and update its window totals."""
        if window_id < 0:
            raise ValueError("window_id must be non-negative.")
        costs = (reexecution_cost_usd, reuse_cost_usd)
        if any(not isinstance(value, (int, float)) or not isfinite(value) or value < 0.0 for value in costs):
            raise ValueError("execution costs must be finite and non-negative.")
        reuse_saving_usd = max(reexecution_cost_usd - reuse_cost_usd, 0.0)
        metadata_json = canonical_json(metadata or {})
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM view_headers WHERE view_id = ?", (view_id,)).fetchone() is None:
                raise KeyError(f"Unknown materialized view: {view_id!r}.")
            cursor = connection.execute(
                """
                INSERT INTO view_reuse_events (
                    view_id, window_id, query_execution_id,
                    reexecution_cost_usd, reuse_cost_usd,
                    relation, strategy, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    view_id,
                    window_id,
                    query_execution_id,
                    reexecution_cost_usd,
                    reuse_cost_usd,
                    relation,
                    strategy,
                    metadata_json,
                ),
            )
            connection.execute(
                """
                INSERT INTO view_workload_windows
                    (view_id, window_id, reuse_count, reexecution_cost_usd,
                     reuse_cost_usd, reuse_saving_usd)
                VALUES (?, ?, 1, ?, ?, ?)
                ON CONFLICT(view_id, window_id) DO UPDATE SET
                    reuse_count = reuse_count + 1,
                    reexecution_cost_usd = reexecution_cost_usd + excluded.reexecution_cost_usd,
                    reuse_cost_usd = reuse_cost_usd + excluded.reuse_cost_usd,
                    reuse_saving_usd = reuse_saving_usd + excluded.reuse_saving_usd
                """,
                (
                    view_id,
                    window_id,
                    reexecution_cost_usd,
                    reuse_cost_usd,
                    reuse_saving_usd,
                ),
            )
            return int(cursor.lastrowid)

    def load_workload_history(
        self,
        view_id: str,
        *,
        before_window_id: int,
        limit: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Load completed windows newest-first, filling missing windows with zero."""
        if before_window_id < 0 or limit < 0:
            raise ValueError("before_window_id and limit must be non-negative.")
        if self.get_view(view_id) is None:
            raise KeyError(f"Unknown materialized view: {view_id!r}.")
        window_ids = list(range(before_window_id - 1, max(before_window_id - limit, 0) - 1, -1))
        if not window_ids:
            return (), ()
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT window_id, reuse_count, update_count
                FROM view_workload_windows
                WHERE view_id = ? AND window_id < ?
                ORDER BY window_id DESC LIMIT ?
                """,
                (view_id, before_window_id, limit),
            ).fetchall()
        counts = {row[0]: (row[1], row[2]) for row in rows}
        return (
            tuple(counts.get(window_id, (0, 0))[0] for window_id in window_ids),
            tuple(counts.get(window_id, (0, 0))[1] for window_id in window_ids),
        )

    def load_workload_value_history(
        self, view_id: str, *, before_window_id: int, limit: int
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Load completed-window monetary totals newest-first."""
        if before_window_id < 0 or limit < 0:
            raise ValueError("before_window_id and limit must be non-negative.")
        window_ids = list(range(before_window_id - 1, max(before_window_id - limit, 0) - 1, -1))
        if not window_ids:
            return (), ()
        if self.get_view(view_id) is None:
            raise KeyError(f"Unknown materialized view: {view_id!r}.")
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT window_id, reuse_saving_usd, maintenance_cost_usd
                FROM view_workload_windows
                WHERE view_id = ? AND window_id < ?
                ORDER BY window_id DESC LIMIT ?
                """,
                (view_id, before_window_id, limit),
            ).fetchall()
        values = {row[0]: (row[1], row[2]) for row in rows}
        return (
            tuple(values.get(window_id, (0.0, 0.0))[0] for window_id in window_ids),
            tuple(values.get(window_id, (0.0, 0.0))[1] for window_id in window_ids),
        )

    def load_views_by_source(self, source_id: str) -> list[MaterializedViewMetadata]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT mv.* FROM view_headers AS mv
                JOIN view_sources AS source ON source.view_id = mv.view_id
                WHERE source.source_id = ? AND mv.readable = 1
                ORDER BY mv.view_id
                """,
                (source_id,),
            ).fetchall()
        return [self._row_to_metadata(row) for row in rows]

    def load_view(self, view_id: str, *, schema: type[BaseModel]) -> MaterializedViewDataset:
        metadata = self.get_view(view_id)
        if metadata is None:
            raise KeyError(f"Unknown materialized view: {view_id!r}.")
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT row_json FROM materialized_view_rows WHERE view_id = ? ORDER BY row_index",
                (view_id,),
            ).fetchall()
        return MaterializedViewDataset(
            mv_name=metadata.view_name,
            view_id=metadata.view_id,
            records=[dict(json.loads(row[0])) for row in rows],
            schema=schema,
            view_version=metadata.view_version,
        )

    def _select_one(self, where: str, parameters: tuple[str, ...]) -> MaterializedViewMetadata | None:
        rows = self._select_many(where, parameters)
        return rows[0] if rows else None

    def _select_many(self, where: str, parameters: tuple[str, ...]) -> list[MaterializedViewMetadata]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                f"SELECT * FROM view_headers WHERE {where} ORDER BY view_id",
                parameters,
            ).fetchall()
        return [self._row_to_metadata(row) for row in rows]

    @staticmethod
    def _row_to_metadata(row: sqlite3.Row) -> MaterializedViewMetadata:
        return MaterializedViewMetadata(
            view_id=row["view_id"],
            query_id=row["query_id"],
            view_name=row["view_name"],
            view_version=row["view_version"],
            source_versions=dict(json.loads(row["source_versions_json"])),
            source_keys=dict(json.loads(row["source_keys_json"])),
            output_schema_fingerprint=row["output_schema_fingerprint"],
            row_count=row["row_count"],
            readable=bool(row["readable"]),
            materialization=row["materialization"],
            decision_field=row["decision_field"],
            filter_node_id=row["filter_node_id"],
        )
