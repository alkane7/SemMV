"""Physical subset reuse: V=False rows are rejected; V=True rows are judged by the LLM."""

from __future__ import annotations

from palimpzest.semmv.operators._phyannotatedreuse import (
    _PhysicalAnnotatedReuse,
    _PhysicalAnnotatedReuseAlgo,
)
from palimpzest.semmv.operators.partialreuse import PartialReuse

__all__ = ["PhysicalPartialReuse", "PhysicalPartialReuseAlgo"]


class PhysicalPartialReuse(_PhysicalAnnotatedReuse):
    """Reject every V=False row and judge the V=True rows with Q."""

    _logical_class = PartialReuse
    _llm_decision = True
    _direct_result = False


class PhysicalPartialReuseAlgo(_PhysicalAnnotatedReuseAlgo):
    """Reject every V=False row and run the two-sided scan algorithm on the V=True rows."""

    _baseline_class = PhysicalPartialReuse
