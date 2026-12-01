"""Physical exclusive reuse: V=True rows are rejected; V=False rows are judged by the LLM."""

from __future__ import annotations

from palimpzest.semmv.operators._phyannotatedreuse import _PhysicalAnnotatedReuse, _PhysicalAnnotatedReuseAlgo
from palimpzest.semmv.operators.exclusivereuse import ExclusiveReuse


class PhysicalExclusiveReuse(_PhysicalAnnotatedReuse):
    """Reject every V=True row and judge the V=False rows with Q."""

    _logical_class = ExclusiveReuse
    _llm_decision = False
    _direct_result = False


class PhysicalExclusiveReuseAlgo(_PhysicalAnnotatedReuseAlgo):
    """Reject every V=True row and run the two-sided scan algorithm on the V=False rows."""

    _baseline_class = PhysicalExclusiveReuse
