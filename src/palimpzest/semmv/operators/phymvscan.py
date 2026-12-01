"""Physical scan of a materialized view."""

from __future__ import annotations

from typing import Any

from palimpzest.query.operators.scan import MarshalAndScanDataOp


class PhysicalMVScan(MarshalAndScanDataOp):
    """Read every row of one stored view version."""

    def __init__(
        self,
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

        super().__init__(datasource, *args, **kwargs)
        self.mv_name = mv_name
        self.view_id = view_id
        self.view_version = view_version

    def naive_cost_estimates(self, source_op_cost_estimates, input_record_size_in_bytes):
        from palimpzest.semmv.cost.costmodel import mv_scan_estimates

        return mv_scan_estimates(self.datasource, input_record_size_in_bytes)

    def get_id_params(self) -> dict:
        id_params = super().get_id_params()
        return {
            "mv_name": self.mv_name,
            "view_id": self.view_id,
            "view_version": self.view_version,
            **id_params,
        }

    def get_op_params(self) -> dict:
        op_params = super().get_op_params()
        return {
            "mv_name": self.mv_name,
            "view_id": self.view_id,
            "view_version": self.view_version,
            **op_params,
        }
