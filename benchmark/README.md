# SemMV Benchmark

Five tables from Amazon Reviews, PubMed, and AI Stack Exchange support ten workload traces for evaluating semantic view reuse and maintenance as queries and data change over time.

## Data sources

Each query applies a natural-language predicate to the text fields of a single table.

| Dataset | Table | Rows | Text fields |
|---|---|---:|---|
| Amazon Reviews | Reviews | 3,180 | `review_title`, `review_text` |
| PubMed | Articles | 3,000 | `title`, `abstract` |
| AI Stack Exchange | Questions | 3,000 | `title`, `body_text` |
| AI Stack Exchange | Answers | 3,339 | `body_text` |
| AI Stack Exchange | Comments | 7,317 | `body_text` |

The [table catalog](data/table_catalog.json) links each table to its source rows, schema, predicate definitions, and row-level reference labels.

## Workload traces

Group A varies how queries relate to earlier queries. Group B varies how the underlying tables change. Each trace includes a History workload, a subsequent Execution workload, and candidate materialized views (MVs) drawn from History queries.

| Trace | Scenario | History (Q/W) | Execution (Q/W) | MVs |
|---|---|---:|---:|---:|
| A1 | Repeated queries | 16/4 | 8/2 | 4 |
| A2 | Progressive drill-down | 16/8 | 7/4 | 6 |
| A3 | Progressive roll-up | 18/8 | 7/5 | 6 |
| A4 | Independent queries | 14/6 | 6/4 | 5 |
| A5 | Topic shift and return | 14/6 | 24/14 | 3 |
| B1 | Frequent small changes | 16/10 | 16/10 | 6 |
| B2 | Periodic bulk changes | 16/12 | 32/24 | 6 |
| B3 | Append-only arrivals | 16/8 | 32/16 | 6 |
| B4 | Metadata updates | 16/8 | 16/8 | 6 |
| B5 | Cascading changes | 16/8 | 16/8 | 6 |

Q counts queries. W counts write batches (inserts, updates, or deletes).

[suite.json](suite.json) lists the trace directories. The [replay guide](trace/README.md) describes event timing, data changes, and scoring.
