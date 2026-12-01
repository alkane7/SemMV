"""Logical exclusive reuse of a materialized view."""

from palimpzest.semmv.operators._annotatedreuse import _AnnotatedReuse


class ExclusiveReuse(_AnnotatedReuse):
    """Filter the input by Q, where Q and the view predicate V are disjoint: only rows that fail V can satisfy Q."""

    _relation_name = "EXCLUSIVE"
