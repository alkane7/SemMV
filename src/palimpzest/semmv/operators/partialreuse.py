"""Logical subset reuse of a materialized view."""

from palimpzest.semmv.operators._annotatedreuse import _AnnotatedReuse


class PartialReuse(_AnnotatedReuse):
    """Filter the input by Q, where Q implies the view predicate V: only rows that satisfy V can satisfy Q."""

    _relation_name = "SUBSET"
