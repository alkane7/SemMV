"""Build SemMV runtime objects from SemMVConfig and connect them to the optimizer."""

from dataclasses import dataclass
from typing import Any

from palimpzest.query.optimizer.primitives import Group, LogicalExpression
from palimpzest.semmv.reuse.plan_scope import find_base_source_group
from palimpzest.semmv.reuse.types import CurrentSource
from palimpzest.semmv.source import compute_schema_fingerprint, load_source_snapshot


class CurrentSourceResolver:
    """Resolve source identity, caching snapshots for one planning invocation."""

    def __init__(self, source_key: str | None):
        self.source_key = source_key
        self._sources = {}

    def __call__(self, expression: LogicalExpression, groups: dict[int, Group]) -> CurrentSource:
        if len(expression.input_group_ids) != 1:
            raise ValueError("SemMV requires a supported single-source input.")
        group_id = find_base_source_group(expression.input_group_ids[0], groups, set())
        if group_id is None:
            raise ValueError("SemMV cannot resolve this input to a supported single source.")
        base = next(iter(groups[group_id].logical_expressions)).operator
        root = base.datasource
        cache_key = id(root)
        if cache_key not in self._sources:
            snapshot = load_source_snapshot(root, self.source_key)
            self._sources[cache_key] = CurrentSource(
                source_id=snapshot.source_id,
                source_version=snapshot.source_version,
                schema_fingerprint=compute_schema_fingerprint(root.schema),
                source_key=self.source_key,
            )
        return self._sources[cache_key]


class MVReuseAccess:
    """Expose stored views to the optimizer: list the views of a source, load a view, report its freshness.

    ``describe_materialization(header)`` returns the view's ``AnnotatedSource``; a view for which it returns None is
    not offered for reuse.
    """

    def __init__(
        self,
        storage,
        query_store,
        describe_materialization=None,
        rewrite_observer=None,
        query_completion_observer=None,
        view_access_coordinator=None,
        refresh_estimator=None,
        unselected_candidate_observer=None,
    ):
        self.storage = storage
        self.query_store = query_store
        self.describe_materialization = describe_materialization or (lambda header: None)
        self.rewrite_observer = rewrite_observer
        self.query_completion_observer = query_completion_observer
        self.view_access_coordinator = view_access_coordinator
        # refresh_estimator(view_id, source_id, source_version) -> RefreshEstimate | None; without it a stale view
        # cannot be resolved.
        self.refresh_estimator = refresh_estimator
        # view_id -> source versions the view was planned against.
        self._planned_source_versions: dict[str, dict[str, str]] = {}
        self.unselected_candidate_observer = unselected_candidate_observer
        # view_id -> views offered to the optimizer during planning (diagnostics only).
        self._resolved_candidates: dict[str, dict] = {}

    def views(self, source):
        import logging

        from palimpzest.semmv.reuse.types import ReusableView

        candidates = []
        for header in self.storage.load_views_by_source(source.source_id):
            try:
                if not header.readable:
                    continue
                candidates.append(
                    ReusableView(
                        metadata=header,
                        query=self.query_store.load(header.query_id),
                        annotation=self.describe_materialization(header),
                    )
                )
            except (OSError, ValueError, KeyError) as exc:
                logging.getLogger(__name__).warning("Skipping MV %s: %s", header.view_id, exc)
        return candidates

    def resolve(self, option, schema):
        """Load the stored version of one candidate view for planning.

        A stale view is loaded as stored and carries its estimated refresh cost in ``semmv_refresh``, which the cost
        model adds to every plan that scans the view.
        """
        header = option.view.metadata
        current = self.storage.get_view(header.view_id)
        if current is None or not current.readable:
            raise ValueError("Selected MV is unavailable.")
        refresh = None
        if option.source_id is not None and option.source_version is not None:
            expected_versions = {option.source_id: option.source_version}
            if current.source_versions != expected_versions:
                if self.refresh_estimator is None:
                    raise ValueError("Selected MV is stale and its refresh cannot be estimated.")
                refresh = self.refresh_estimator(
                    header.view_id, option.source_id, option.source_version,
                )
                if refresh is None:
                    raise ValueError("Selected MV is stale and cannot be refreshed.")
            self._planned_source_versions[header.view_id] = expected_versions
        elif current.view_version != header.view_version:
            raise ValueError("Selected MV changed before it could be resolved.")
        datasource = self.storage.load_view(header.view_id, schema=schema)
        if datasource.view_version != current.view_version:
            raise ValueError("MV changed while loading.")
        datasource.semmv_refresh = refresh
        candidate = self._resolved_candidates.setdefault(
            header.view_id,
            {"view_id": header.view_id, "view_name": header.view_name,
             "relations": set(), "strategies": set(), "refresh": refresh},
        )
        candidate["relations"].add(option.relation.value)
        candidate["strategies"].add(option.strategy.value)
        return datasource

    def report_unselected(self, execution_id, used_view_ids, attempted_view_ids) -> list[dict]:
        """Report the validated views that no executed or attempted plan used (diagnostics only)."""
        unselected = []
        for view_id, candidate in self._resolved_candidates.items():
            if view_id in used_view_ids or view_id in attempted_view_ids:
                continue
            refresh = candidate["refresh"]
            unselected.append({
                "view_id": view_id,
                "view_name": candidate["view_name"],
                "relations": sorted(candidate["relations"]),
                "strategies": sorted(candidate["strategies"]),
                "stale": refresh is not None,
                "refresh_action": None if refresh is None else refresh.action.value,
                "refresh_rows": 0 if refresh is None else refresh.rows,
                "refresh_cost_charged_usd": 0.0 if refresh is None else refresh.cost_usd,
                "refresh_maintenance_cost_usd": 0.0 if refresh is None else refresh.maintenance_cost_usd,
                "refresh_time_secs": 0.0 if refresh is None else refresh.time_secs,
                "refresh_scheduled": False if refresh is None else refresh.scheduled,
                "plan_used_other_views": bool(used_view_ids),
            })
        if unselected and callable(self.unselected_candidate_observer):
            self.unselected_candidate_observer(execution_id, unselected)
        return unselected

    def view_freshness(self, view_id: str, view_version: str | None) -> str:
        """Compare a planned view version with the stored one.

        Returns ``"current"`` (the stored version is the planned one and matches the planned source), ``"refreshed"``
        (a different version is stored) or ``"stale"`` (the view is unreadable or behind the planned source).
        """
        current = self.storage.get_view(view_id)
        if current is None or not current.readable:
            return "stale"
        if view_version is not None and current.view_version != view_version:
            return "refreshed"
        expected = self._planned_source_versions.get(view_id)
        if expected is not None and current.source_versions != expected:
            return "stale"
        return "current"

    def rebind_view(self, view_id: str, schema):
        """Load the stored view after a refresh; raises unless it matches the source version it was planned against.

        The caller must hold query access for ``view_id`` so the stored version cannot change during the load.
        """
        current = self.storage.get_view(view_id)
        if current is None or not current.readable:
            raise ValueError("Selected MV is unavailable after maintenance.")
        expected = self._planned_source_versions.get(view_id)
        if expected is not None and current.source_versions != expected:
            raise ValueError("Selected MV was not refreshed to the planned source version.")
        datasource = self.storage.load_view(view_id, schema=schema)
        if datasource.view_version != current.view_version:
            raise ValueError("MV changed while rebinding the selected plan.")
        datasource.semmv_refresh = None
        return datasource


@dataclass(frozen=True)
class SemMVRuntime:
    """Runtime objects the optimizer needs; built once per query from SemMVConfig."""

    pipeline: Any
    source_resolver: Any
    view_provider: Any
    datasource_resolver: Any
    rewrite_observer: Any | None = None
    query_completion_observer: Any | None = None
    view_access_coordinator: Any | None = None
    view_freshness: Any | None = None
    view_rebinder: Any | None = None
    unselected_candidate_reporter: Any | None = None


def build_semmv_runtime(config) -> SemMVRuntime | None:
    """Return the runtime for an enabled SemMVConfig, or None when disabled."""
    if config is None or not config.enabled:
        return None
    from palimpzest.semmv.reuse.pipeline import ReusePipeline

    backend = config.backend
    if backend is None:
        raise ValueError("SemMV requires SemMVConfig.backend (an MVManager) when enabled.")
    if hasattr(backend, "storage") and hasattr(backend, "query_store") and not hasattr(backend, "views"):
        backend = MVReuseAccess(
            backend.storage,
            backend.query_store,
            getattr(backend, "describe_materialization", None),
            getattr(backend, "record_rewrite_estimate", None),
            getattr(backend, "record_query_completion", None),
            getattr(backend, "view_access_coordinator", None),
            getattr(backend, "estimate_refresh", None),
            getattr(backend, "record_unselected_reuse_candidates", None),
        )
    if not callable(getattr(backend, "views", None)) or not callable(getattr(backend, "resolve", None)):
        raise TypeError("SemMV backend must provide views(source) and resolve(option, schema).")
    return SemMVRuntime(
        pipeline=ReusePipeline.from_config(config),
        source_resolver=CurrentSourceResolver(config.source_key),
        view_provider=backend.views,
        datasource_resolver=backend.resolve,
        rewrite_observer=getattr(backend, "rewrite_observer", None),
        query_completion_observer=getattr(backend, "query_completion_observer", None),
        view_access_coordinator=getattr(backend, "view_access_coordinator", None),
        view_freshness=getattr(backend, "view_freshness", None),
        view_rebinder=getattr(backend, "rebind_view", None),
        unselected_candidate_reporter=getattr(backend, "report_unselected", None),
    )
