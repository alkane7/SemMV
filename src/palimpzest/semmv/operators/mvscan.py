"""Logical scan of a materialized view."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from palimpzest.query.operators.logical import LogicalOperator


class MVScan(LogicalOperator):
    """Root logical operator that reads the stored version ``view_version`` of the view ``view_id``."""

    def __init__(
        self,
        output_schema: type[BaseModel],
        datasource: Any,
        mv_name: str,
        view_id: str | None = None,
        view_version: str | None = None,
        *args,
        **kwargs,
    ) -> None:
        if not isinstance(mv_name, str) or not mv_name.strip():
            raise ValueError("mv_name must be a non-empty string.")
        if view_version is not None and (not isinstance(view_version, str) or not view_version.strip()):
            raise ValueError("view_version must be a non-empty string when provided.")
        if not hasattr(datasource, "id"):
            raise TypeError("datasource must expose an id attribute.")

        input_schema = kwargs.pop("input_schema", None)
        if input_schema is not None:
            raise ValueError("MVScan is a root operator and cannot have an input_schema.")

        super().__init__(*args, input_schema=None, output_schema=output_schema, **kwargs)
        self.datasource = datasource
        self.mv_name = mv_name
        self.view_id = view_id
        self.view_version = view_version

    @property
    def datasource_id(self) -> str:
        """Identifier of the view's datasource."""
        return self.datasource.id

    def __str__(self) -> str:
        return f"MVScan({self.mv_name}@{self.view_version}, schema={self.output_schema.__name__})"

    def get_logical_id_params(self) -> dict:
        logical_id_params = super().get_logical_id_params()
        return {
            "datasource_id": self.datasource.id,
            "mv_name": self.mv_name,
            "view_id": self.view_id,
            "view_version": self.view_version,
            **logical_id_params,
        }

    def get_logical_op_params(self) -> dict:
        logical_op_params = super().get_logical_op_params()
        return {
            "datasource": self.datasource,
            "mv_name": self.mv_name,
            "view_id": self.view_id,
            "view_version": self.view_version,
            **logical_op_params,
        }
