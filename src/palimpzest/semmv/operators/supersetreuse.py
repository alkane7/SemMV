"""Logical superset reuse of a materialized view."""

from palimpzest.semmv.operators._annotatedreuse import _AnnotatedReuse


class SupersetReuse(_AnnotatedReuse):
    """Filter the input by Q, where the view predicate V implies Q: every row that satisfies V satisfies Q."""

    _relation_name = "SUPERSET"
