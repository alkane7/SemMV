"""Physical superset reuse: V=True rows pass directly; V=False rows are judged by the LLM."""

from __future__ import annotations

from palimpzest.semmv.operators._phyannotatedreuse import _PhysicalAnnotatedReuse, _PhysicalAnnotatedReuseAlgo
from palimpzest.semmv.operators.supersetreuse import SupersetReuse


class PhysicalSupersetReuse(_PhysicalAnnotatedReuse):
    """Keep every V=True row and judge the V=False rows with Q."""

    _logical_class = SupersetReuse
    _llm_decision = False
    _direct_result = True


class PhysicalSupersetReuseAlgo(_PhysicalAnnotatedReuseAlgo):
    """Keep every V=True row and run the two-sided scan algorithm on the V=False rows."""

    _baseline_class = PhysicalSupersetReuse
