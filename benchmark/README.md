# SemMV Benchmark

Five tables from Amazon Reviews, PubMed, and Stack Exchange support ten workload traces (A1-A5 and B1-B5).

- [suite.json](suite.json) lists the traces and their directories.
- [data/table_catalog.json](data/table_catalog.json) lists the tables. Each table directory contains source rows, a schema, predicate definitions, and row-level reference labels.
- [Trace replay](trace/README.md) describes execution and scoring.
