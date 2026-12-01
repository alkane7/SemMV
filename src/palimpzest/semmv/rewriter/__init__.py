"""Optimizer rules that add view-based alternatives to the plan space."""

from palimpzest.semmv.rewriter.implementation import (
    ExclusiveReuseImplementationRule,
    MVScanImplementationRule,
    PartialReuseImplementationRule,
    SupersetReuseImplementationRule,
)
from palimpzest.semmv.rewriter.rewrite import MaterializedViewRewriteRule, ViewDatasourceResolver

SEMMV_TRANSFORMATION_RULES = [MaterializedViewRewriteRule]
SEMMV_IMPLEMENTATION_RULES = [
    MVScanImplementationRule,
    PartialReuseImplementationRule,
    SupersetReuseImplementationRule,
    ExclusiveReuseImplementationRule,
]

__all__ = [
    "ExclusiveReuseImplementationRule",
    "MaterializedViewRewriteRule",
    "MVScanImplementationRule",
    "PartialReuseImplementationRule",
    "SEMMV_IMPLEMENTATION_RULES",
    "SEMMV_TRANSFORMATION_RULES",
    "SupersetReuseImplementationRule",
    "ViewDatasourceResolver",
]
