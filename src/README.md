# Source layout

SemMV is implemented in `palimpzest/semmv/`. The rest of `palimpzest/` is the Palimpzest query engine that SemMV is
built on; it calls into SemMV from the optimizer (`query/optimizer/`) and the query processor (`query/processor/`).

## `palimpzest/semmv/`

| Path | Content |
|---|---|
| `config.py` | `SemMVConfig`: the query-time settings of validation and reuse, with their defaults. |
| `integration.py` | Builds the SemMV runtime from `SemMVConfig` and connects it to the optimizer. |
| `models.py`, `source.py`, `versioning.py` | Shared data contracts, source snapshots and change detection, deterministic view identifiers and content versions. |
| `mv/` | Materialized views: storage, access and maintenance. |
| `reuse/` | Finding the views a query can reuse, and the partial-reuse algorithm. |
| `rewriter/` | Rules that add view-based alternatives to the optimizer's plan space. |
| `operators/` | Logical and physical operators that answer a semantic filter from a view. |
| `cost/` | Cost estimates of the view-based plans. |

### `mv/`: storage and maintenance

- `pipeline.py`: `MaterializedViewPipeline`, the entry point for registering tables, creating views, running queries
  and applying mutations.
- `mv_storage/`, `query_store.py`: view rows and metadata in SQLite; the stored query of each view.
- `mv_manager.py`, `view_access.py`: coordination of view maintenance and of concurrent readers and writers.
- `maintenance.py`, `maintenance_value.py`, `reuse_history.py`: the lazy, eager and history-based maintenance
  policies, and the reuse history the last one reads.
- `maintenance_worker.py`, `maintenance_metrics.py`: the background worker that refreshes views, and its metrics.

### `reuse/`: validation and partial reuse

- `validation/structural/`: candidate views whose source matches the source of the query's semantic filter.
- `validation/embedding/`: embedding filter over the candidates.
- `validation/relation/`: the LLM relation judge (equivalent, subset, superset, exclusive or independent) and the
  counterexample check that follows it.
- `planning/`, `pipeline.py`, `plan_scope.py`: turn validated relations into rewrite targets for one query expression.
- `algo.py`, `two_sided.py`: the two-sided scan algorithm, which ranks the rows a view leaves undecided and sends only
  the uncertain middle of the ranking to the LLM.

### `rewriter/` and `operators/`

- `rewriter/rewrite.py`, `rewriter/implementation.py`: logical rewrite rules and physical implementation rules.
- `operators/mvscan.py`, `phymvscan.py`: answer an equivalent filter by reading the stored decisions.
- `operators/partialreuse.py`, `supersetreuse.py`, `exclusivereuse.py` and their `phy*` counterparts: subset, superset
  and exclusive reuse, where the view decides part of the rows and the LLM judges the rest.
