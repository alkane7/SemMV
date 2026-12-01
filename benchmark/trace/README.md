# SemMV Trace Replay

Load the source rows listed in `initial_row_ids.json`. Replay `history_events.jsonl`, then `execution_events.jsonl`, in file order. Carry the database state across stages. For Execution-only replay, load `execution_initial_rows.jsonl` as the starting database.

Measure `scheduled_offset_ms` from the start of each stage. For events with a transaction, apply only `transaction.effects`, once, as an atomic write.

Score each query against its stage's `*_reference_results.jsonl` using the supplied weak labels. Exclude uncertain rows. [semantic_update_labels.jsonl](semantic_update_labels.jsonl) records labels for updated text.

Each trace's `mv_definitions.json` lists its preset materialized views and their source History queries.
