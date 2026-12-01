"""Manage a tabular data source stored in a CSV file."""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_scalar
from pydantic import BaseModel

from palimpzest.core.data.datamanager.datamanager import DataManager, MaintenanceEngine, SourceChange
from palimpzest.core.data.iter_dataset import MemoryDataset
from palimpzest.core.lib.schemas import create_schema_from_df


class TableDataManager(DataManager):
    """Read and modify a table whose source of truth is a CSV file."""

    def __init__(
        self,
        id: str,
        file_path: str | Path,
        schema: type[BaseModel] | list[dict] | None = None,
        mv_engine: MaintenanceEngine | None = None,
        source_key: str | None = None,
    ) -> None:
        path = Path(file_path).expanduser().resolve()
        if path.suffix.lower() != ".csv":
            raise ValueError("TableDataManager currently supports only CSV files.")
        if not path.is_file():
            raise FileNotFoundError(f"CSV file does not exist: {path}")

        self._file_path = path
        # Inside batch_changes() the batching thread works on an in-memory copy of the table.
        self._buffer_owner: int | None = None
        self._buffer: pd.DataFrame | None = None
        self._buffer_dirty = False
        table = self._read_table()
        if schema is None:
            schema = create_schema_from_df(table)
        super().__init__(id=id, schema=schema, mv_engine=mv_engine, source_key=source_key)

    @property
    def file_path(self) -> Path:
        """The path of the managed CSV file."""
        return self._file_path

    def _insert(
        self,
        *,
        records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
        **kwargs,
    ) -> int:
        """Append records to the CSV and return the number of inserted rows."""
        new_rows = self._records_to_dataframe(records)
        if new_rows.empty:
            return 0

        table = self._read_table()
        self._validate_exact_columns(new_rows, table)
        # Object columns keep the CSV text unchanged and avoid pandas' warning about all-NA columns.
        updated_table = pd.concat(
            [table.astype(object), new_rows.loc[:, table.columns].astype(object)],
            ignore_index=True,
        )
        self._write_table(updated_table)

        self._notify_changed(SourceChange(inserted=True))

        return len(new_rows)

    def _delete(self, *, where: dict[str, Any], **kwargs) -> int:
        """Delete rows matching ``where`` and return the number deleted."""
        table = self._read_table()
        matches = self._matching_rows(table, where)
        deleted_count = int(matches.sum())
        if deleted_count:
            self._write_table(table.loc[~matches].reset_index(drop=True))
        if deleted_count:
            self._notify_changed(SourceChange(deleted=True))

        return deleted_count

    def _update(
        self,
        *,
        where: dict[str, Any],
        values: dict[str, Any],
        **kwargs,
    ) -> int:
        """Update rows matching ``where`` and return the number updated."""
        if not isinstance(values, dict) or not values:
            raise ValueError("values must be a non-empty dictionary.")

        table = self._read_table()
        self._validate_columns(values, table, argument_name="values")
        for value in values.values():
            if not is_scalar(value):
                raise TypeError("Update values must be scalar CSV cell values.")

        matches = self._matching_rows(table, where)
        updated_count = int(matches.sum())
        if updated_count:
            for column, value in values.items():
                table.loc[matches, column] = value
            self._write_table(table)

        if updated_count:
            self._notify_changed(SourceChange(updated_columns=frozenset(values)))

        return updated_count

    def _get_data(self, **kwargs) -> MemoryDataset:
        """Return the latest CSV contents as a Palimpzest ``MemoryDataset``."""
        return MemoryDataset(id=self.id, vals=self._read_table(), schema=self.schema)

    @contextmanager
    def batch_changes(self) -> Iterator[None]:
        """One logical write: one notification, and the CSV is read and written once.

        The batching thread mutates an in-memory copy, which is written back atomically when the outermost
        batch ends, before the notification is sent. Other threads keep reading the last committed CSV.
        """
        outermost = self._batch_depth == 0
        if outermost:
            self._buffer_owner, self._buffer, self._buffer_dirty = threading.get_ident(), None, False
        try:
            with super().batch_changes():  # sends the notification after the flush below
                try:
                    yield
                finally:
                    if outermost and self._buffer_dirty:
                        self._write_csv(self._buffer)
        finally:
            if outermost:
                self._buffer_owner, self._buffer, self._buffer_dirty = None, None, False

    def _buffering(self) -> bool:
        return self._buffer_owner == threading.get_ident()

    def _read_table(self) -> pd.DataFrame:
        if self._buffering():
            if self._buffer is None:
                self._buffer = self._read_csv()
            return self._buffer
        return self._read_csv()

    def _write_table(self, table: pd.DataFrame) -> None:
        if self._buffering():
            self._buffer, self._buffer_dirty = table, True
            return
        self._write_csv(table)

    def _read_csv(self) -> pd.DataFrame:
        try:
            return pd.read_csv(self._file_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV file has no header: {self._file_path}") from exc

    def _write_csv(self, table: pd.DataFrame) -> None:
        """Atomically replace the managed CSV with ``table``."""
        file_descriptor, temporary_name = tempfile.mkstemp(
            dir=self._file_path.parent,
            prefix=f".{self._file_path.name}.",
            suffix=".tmp",
        )
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        try:
            table.to_csv(temporary_path, index=False)
            os.replace(temporary_path, self._file_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _records_to_dataframe(
        records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> pd.DataFrame:
        if isinstance(records, pd.DataFrame):
            return records.copy()
        if isinstance(records, dict):
            return pd.DataFrame([records])
        if isinstance(records, list) and all(isinstance(record, dict) for record in records):
            return pd.DataFrame(records)
        raise TypeError("records must be a dictionary, list of dictionaries, or DataFrame.")

    @staticmethod
    def _validate_exact_columns(records: pd.DataFrame, table: pd.DataFrame) -> None:
        expected_columns = set(table.columns)
        actual_columns = set(records.columns)
        if actual_columns != expected_columns:
            missing = sorted(expected_columns - actual_columns)
            unexpected = sorted(actual_columns - expected_columns)
            raise ValueError(
                f"Inserted records must have exactly the CSV columns; missing={missing}, unexpected={unexpected}."
            )

    @staticmethod
    def _validate_columns(
        columns: dict[str, Any],
        table: pd.DataFrame,
        *,
        argument_name: str,
    ) -> None:
        unknown_columns = sorted(set(columns) - set(table.columns))
        if unknown_columns:
            raise ValueError(f"Unknown columns in {argument_name}: {unknown_columns}.")

    @classmethod
    def _matching_rows(cls, table: pd.DataFrame, where: dict[str, Any]) -> pd.Series:
        if not isinstance(where, dict) or not where:
            raise ValueError("where must be a non-empty dictionary.")
        cls._validate_columns(where, table, argument_name="where")

        matches = pd.Series(True, index=table.index, dtype=bool)
        for column, expected_value in where.items():
            if not is_scalar(expected_value):
                raise TypeError("where values must be scalar CSV cell values.")
            if pd.isna(expected_value):
                matches &= table[column].isna()
            else:
                column_values = table[column]
                matched = column_values.eq(cls._as_column_value(column_values, expected_value))
                if isinstance(expected_value, str) and column_values.dtype == object:
                    # A buffered table mixes cells read from CSV with inserted ones; compare them as text.
                    matched |= column_values.map(lambda cell: str(cell) == expected_value)
                matches &= matched
        return matches

    @staticmethod
    def _as_column_value(column: pd.Series, value: Any) -> Any:
        """Convert a text ``where`` value to the numeric dtype ``read_csv`` inferred for the column, so that a
        key given as text matches; a non-numeric text matches nothing."""
        if not isinstance(value, str) or not pd.api.types.is_numeric_dtype(column):
            return value
        parse = int if pd.api.types.is_integer_dtype(column) else float
        try:
            return parse(value.strip())
        except ValueError:
            return value
