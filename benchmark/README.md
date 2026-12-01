# SemMV Benchmark

Five tables from Amazon Reviews, PubMed, and AI Stack Exchange support ten workload traces for evaluating semantic view reuse and maintenance as queries and data change over time.

## Data sources

Each query applies a natural-language predicate to the text fields of a single table.

| Dataset | Table | Source rows | Text fields |
|---|---|---:|---|
| Amazon Reviews | Reviews | 3,180 | `review_title`, `review_text` |
| PubMed | Articles | 3,000 | `title`, `abstract` |
| AI Stack Exchange | Questions | 3,000 | `title`, `body_text` |
| AI Stack Exchange | Answers | 3,339 | `body_text` |
| AI Stack Exchange | Comments | 7,317 | `body_text` |

The ten traces contain 70 distinct semantic filter queries. The [table catalog](data/table_catalog.json) links each table to its source rows, schema, predicate definitions, and row-level reference labels.

## Workload traces

Group A varies how queries relate to earlier queries. Group B varies how the underlying tables change. Each trace includes a History workload, a subsequent Execution workload, and candidate materialized views (MVs) drawn from History queries.

| Trace | Scenario | History (Q/W) | Execution (Q/W) | MVs |
|---|---|---:|---:|---:|
| [A1](trace/A1_repeat_dashboard/) | Repeated queries | 16/4 | 8/2 | 4 |
| [A2](trace/A2_drill_down/) | Progressive drill-down | 16/8 | 7/4 | 6 |
| [A3](trace/A3_roll_up/) | Progressive roll-up | 18/8 | 7/5 | 6 |
| [A4](trace/A4_independent_control/) | Independent queries | 14/6 | 6/4 | 5 |
| [A5](trace/A5_drift_and_return/) | Topic shift and return | 14/6 | 24/14 | 3 |
| [B1](trace/B1_frequent_small_changes/) | Frequent small changes | 16/10 | 16/10 | 6 |
| [B2](trace/B2_periodic_bulk_refresh/) | Periodic bulk changes | 16/12 | 32/24 | 6 |
| [B3](trace/B3_append_only_stream/) | Append-only arrivals | 16/8 | 32/16 | 6 |
| [B4](trace/B4_attribute_updates/) | Metadata updates | 16/8 | 16/8 | 6 |
| [B5](trace/B5_cascading_changes/) | Cascading changes | 16/8 | 16/8 | 6 |

Q counts queries. W counts write batches (inserts, updates, or deletes).

[suite.json](suite.json) lists the trace directories. The [replay guide](trace/README.md) describes event timing, data changes, and scoring.

To run trace A2 with SemMV, see the [end-to-end example](../experiments/e2e/README.md).
