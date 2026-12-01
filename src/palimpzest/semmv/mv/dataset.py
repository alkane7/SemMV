"""Dataset backed by a query-time snapshot of a materialized view."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from palimpzest.core.data.dataset import Dataset
from palimpzest.core.data.iter_dataset import IterDataset
from palimpzest.semmv.operators.mvscan import MVScan


class MaterializedViewDataset(IterDataset):
    """Expose the rows of a materialized view, given as records or as a CSV file, as a root Palimpzest dataset."""

    def __init__(
        self,
        mv_name: str,
        schema: type[BaseModel],
        view_id: str | None = None,
        view_version: str | None = None,
        file_path: str | Path | None = None,
        records: list[dict[str, Any]] | None = None,
    ) -> None:
        self.mv_name = mv_name
        self.view_id = view_id
        self.view_version = view_version
        if (file_path is None) == (records is None):
            raise ValueError("Pass exactly one of file_path or records.")
        self.file_path = Path(file_path).expanduser().resolve() if file_path is not None else None
        self._table = pd.read_csv(self.file_path) if self.file_path is not None else pd.DataFrame(records)

        dataset_id = f"mv:{mv_name}"
        # The logical scan validates its datasource identity before Dataset initialization.
        self._id = dataset_id
        operator = MVScan(
            datasource=self,
            mv_name=mv_name,
            view_id=view_id,
            view_version=view_version,
            output_schema=schema,
        )
        # IterDataset.__init__ would install BaseScan; call Dataset.__init__ directly to keep MVScan.
        Dataset.__init__(
            self,
            sources=None,
            operator=operator,
            schema=schema,
            id=dataset_id,
        )

    def __len__(self) -> int:
        return len(self._table)

    def __getitem__(self, idx: int) -> dict:
        return self._table.iloc[idx].to_dict()


