"""Read the benchmark and compile trace queries into Palimpzest plans."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from palimpzest.core.data.dataset import Dataset
    from palimpzest.semmv.mv.pipeline import MaterializedViewPipeline


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


class TraceBenchmark:
    """One trace of the benchmark: its tables, view definitions, queries, mutations and reference results."""

    def __init__(self, benchmark_root: Path, trace_id: str) -> None:
        self.root = benchmark_root.expanduser().resolve()
        suite = read_json(self.root / "suite.json")
        self.table_catalog: dict[str, dict[str, Any]] = read_json(self.root / suite["table_catalog"])
        try:
            descriptor = next(item for item in suite["traces"] if item["trace_id"] == trace_id)
        except StopIteration as exc:
            raise ValueError(f"Unknown trace ID {trace_id!r}") from exc
        self.descriptor = descriptor
        self.trace_id = trace_id
        self.trace_dir = self.root / descriptor["directory"]
        self._template_catalogs = {
            table_key: read_json(self.root / metadata["directory"] / "operator_templates.json")
            for table_key, metadata in self.table_catalog.items()
        }
        # A table without traditional_conditions.json has no traditional conditions.
        self._condition_catalogs = {
            table_key: (read_json(path) if (path := self.root / metadata["directory"]
                                            / "traditional_conditions.json").is_file() else {"conditions": []})
            for table_key, metadata in self.table_catalog.items()
        }

    @property
    def mv_candidates(self) -> tuple[dict[str, Any], ...]:
        return tuple(read_json(self.trace_dir / "mv_definitions.json").get("candidates", ()))

    def execution_events(self) -> Iterator[dict[str, Any]]:
        return read_jsonl(self.trace_dir / "execution_events.jsonl")

    def execution_reference_results(self) -> Iterator[dict[str, Any]]:
        """Return the reference row sets of the Execution-stage queries."""
        return read_jsonl(self.trace_dir / "execution_reference_results.jsonl")

    def history_reference_results(self) -> Iterator[dict[str, Any]]:
        """Return the reference row sets of the History-stage queries."""
        return read_jsonl(self.trace_dir / "history_reference_results.jsonl")

    def execution_reference(self, event: Mapping[str, Any], stage: str = "execution") -> dict[str, Any]:
        """Return the reference result of one query event of ``stage`` (history or execution)."""
        references = {
            "execution": self.execution_reference_results,
            "history": self.history_reference_results,
        }[stage]
        query_instance_id = event["query_plan"]["query_instance_id"]
        for reference in references():
            if reference["query_instance_id"] == query_instance_id:
                return reference
        raise KeyError(f"No {stage} reference result for {query_instance_id!r}.")

    def history_events(self) -> Iterator[dict[str, Any]]:
        return read_jsonl(self.trace_dir / "history_events.jsonl")

    def history_initial_rows(self) -> dict[str, list[dict[str, Any]]]:
        """Return the rows of every table before the History stage, typed by the dataset profile of the table.

        The rows are those listed in ``initial_row_ids.json``, in that order."""
        initial = read_json(self.trace_dir / "initial_row_ids.json")["initial"]
        tables: dict[str, list[dict[str, Any]]] = {}
        for table_key, row_ids in initial.items():
            metadata = self.table_catalog[table_key]
            profile = read_json(self.root / metadata["directory"] / "dataset_profile.json")
            frame = pd.read_csv(
                self.root / metadata["directory"] / profile["source"]["path"],
                dtype=str, keep_default_na=False,
            )
            by_id = {row[metadata["primary_key"]]: row for row in frame.to_dict(orient="records")}
            types, nullable = profile["field_types"], set(profile.get("nullable_fields", ()))
            tables[table_key] = [_typed_row(by_id[str(row_id)], types, nullable) for row_id in row_ids]
        return tables

    def write_execution_sources(
        self,
        directory: Path,
        *,
        rows_per_table: int | None = None,
        keep_keys: Mapping[str, set[str]] | None = None,
    ) -> dict[str, Path]:
        """Write the tables at the start of the Execution stage as one CSV per table; returns the paths."""
        rows: dict[str, list[dict[str, Any]]] = {}
        for item in read_jsonl(self.trace_dir / "execution_initial_rows.jsonl"):
            rows.setdefault(item["table_key"], []).append(item["row"])
        return self._write_sources(rows, directory, rows_per_table=rows_per_table, keep_keys=keep_keys)

    def write_history_sources(
        self,
        directory: Path,
        *,
        rows_per_table: int | None = None,
        keep_keys: Mapping[str, set[str]] | None = None,
    ) -> dict[str, Path]:
        """Write the tables before the History stage as one CSV per table; returns the paths."""
        return self._write_sources(
            self.history_initial_rows(), directory, rows_per_table=rows_per_table, keep_keys=keep_keys,
        )

    def _write_sources(
        self,
        rows_by_table: Mapping[str, list[dict[str, Any]]],
        directory: Path,
        *,
        rows_per_table: int | None,
        keep_keys: Mapping[str, set[str]] | None,
    ) -> dict[str, Path]:
        """Write one CSV per table. ``rows_per_table`` truncates each table; ``keep_keys`` keeps rows beyond the
        limit by primary key, so that replayed updates and deletes still find them."""
        directory.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for table_key, table_rows in rows_by_table.items():
            primary_key = self.table_catalog[table_key]["primary_key"]
            retain = (keep_keys or {}).get(table_key, set())
            selected = [
                row for index, row in enumerate(table_rows)
                if rows_per_table is None or index < rows_per_table or str(row[primary_key]) in retain
            ]
            # Keep the column order of the source CSV: it is the field order of every filter prompt.
            frame = pd.DataFrame(selected)
            order = self.source_columns(table_key)
            frame = frame[[c for c in order if c in frame.columns]
                          + sorted(c for c in frame.columns if c not in order)]
            path = directory / f"{table_key}.csv"
            frame.to_csv(path, index=False)
            paths[table_key] = path
        return paths

    def source_columns(self, table_key: str) -> list[str]:
        """Return the columns of the table's source CSV, in header order."""
        metadata = self.table_catalog[table_key]
        profile = read_json(self.root / metadata["directory"] / "dataset_profile.json")
        path = self.root / metadata["directory"] / profile["source"]["path"]
        return list(pd.read_csv(path, nrows=0).columns)

    def register_execution_sources(
        self,
        pipeline: MaterializedViewPipeline,
        directory: Path,
        *,
        rows_per_table: int | None = None,
        keep_keys: Mapping[str, set[str]] | None = None,
    ) -> None:
        self._register(pipeline, self.write_execution_sources(
            directory, rows_per_table=rows_per_table, keep_keys=keep_keys))

    def register_history_sources(
        self,
        pipeline: MaterializedViewPipeline,
        directory: Path,
        *,
        rows_per_table: int | None = None,
        keep_keys: Mapping[str, set[str]] | None = None,
    ) -> None:
        """Write the tables before the History stage and register them with the pipeline."""
        self._register(pipeline, self.write_history_sources(
            directory, rows_per_table=rows_per_table, keep_keys=keep_keys))

    def _register(self, pipeline: MaterializedViewPipeline, paths: Mapping[str, Path]) -> None:
        for table_key, path in paths.items():
            metadata = self.table_catalog[table_key]
            pipeline.add_table(
                source_id=metadata["dataset_id"],
                file_path=path,
                source_key=metadata["primary_key"],
            )

    def history_prefix(self, max_queries: int | None = None) -> list[dict[str, Any]]:
        """Return the History events in order, stopping before query number ``max_queries + 1``."""
        events, queries = [], 0
        for event in self.history_events():
            if event["event_type"] == "query":
                if max_queries is not None and queries >= max_queries:
                    break
                queries += 1
            events.append(event)
        return events

    def mutated_keys(
        self,
        *,
        max_events: int | None = None,
        max_rows_per_effect: int | None = None,
        history_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, set[str]]:
        """Return, per table, the primary keys updated or deleted by ``history_events`` and the Execution stage."""
        keys: dict[str, set[str]] = {}
        execution = [
            event for index, event in enumerate(self.execution_events())
            if max_events is None or index < max_events
        ]
        for event in [*(history_events or ()), *execution]:
            if event["event_type"] == "query":
                continue
            effects = event.get("transaction", {}).get("effects") or (event,)
            for effect in effects:
                mutation = effect["mutation"]
                if effect["event_type"] == "update":
                    touched = [update["key"] for update in mutation["updates"]]
                elif effect["event_type"] == "delete":
                    touched = list(mutation["keys"])
                else:
                    continue
                keys.setdefault(effect["table_key"], set()).update(
                    str(key) for key in touched[:max_rows_per_effect]
                )
        return keys

    def compile_mv_candidate(
        self,
        pipeline: MaterializedViewPipeline,
        candidate: Mapping[str, Any],
    ) -> Dataset:
        """Compile the semantic filter of a view definition over its whole table, without traditional conditions."""
        query = candidate["query"]
        return self.compile_query(
            pipeline,
            table_key=query["table_key"],
            template_id=query["template_id"],
            condition_ids=[],
            parameters=query["parameters"],
        )

    def compile_event_query(
        self,
        pipeline: MaterializedViewPipeline,
        event: Mapping[str, Any],
    ) -> Dataset:
        plan = event["query_plan"]
        bindings = plan["node_bindings"]
        return self.compile_query(
            pipeline,
            table_key=event["table_key"],
            template_id=bindings["semantic_filter"]["template_id"],
            # A query without traditional conditions has no such binding.
            condition_ids=bindings.get("traditional_conditions", {}).get("condition_ids", []),
            parameters=plan["parameters"],
        )

    def compile_query(
        self,
        pipeline: MaterializedViewPipeline,
        *,
        table_key: str,
        template_id: str,
        condition_ids: list[str],
        parameters: Mapping[str, Any],
    ) -> Dataset:
        table = self.table_catalog[table_key]
        query = pipeline.source(table["dataset_id"])
        template = next(
            item for item in self._template_catalogs[table_key]["templates"]
            if item["template_id"] == template_id
        )
        input_fields = [
            field
            for input_spec in template["inputs"]
            for field in input_spec["fields"]
        ]
        query = query.sem_filter(
            template["semantic_spec"]["predicate"],
            depends_on=input_fields,
        )
        conditions = {item["id"]: item for item in self._condition_catalogs[table_key]["conditions"]}
        for condition_id in condition_ids:
            condition = conditions[condition_id]["predicate"]
            if condition["op"] != "always":
                query = query.filter(
                    _traditional_filter(condition, parameters),
                    depends_on=condition["field"],
                )
        return query

    def apply_mutation(
        self,
        pipeline: MaterializedViewPipeline,
        event: Mapping[str, Any],
        *,
        max_rows_per_effect: int | None = None,
    ) -> int:
        """Apply one mutation event, or all effects of its transaction, and return the number of changed rows.

        The event is one logical write: each touched table notifies maintenance once."""
        with pipeline.mutation_batch():
            return self._apply_effects(pipeline, event, max_rows_per_effect=max_rows_per_effect)

    def _apply_effects(
        self,
        pipeline: MaterializedViewPipeline,
        event: Mapping[str, Any],
        *,
        max_rows_per_effect: int | None,
    ) -> int:
        effects = event.get("transaction", {}).get("effects") or (event,)
        changed = 0
        for effect in effects:
            table_key = effect["table_key"]
            source_id = self.table_catalog[table_key]["dataset_id"]
            mutation = effect["mutation"]
            if effect["event_type"] == "insert":
                selected = mutation["rows"][:max_rows_per_effect]
                records = [_csv_safe_row(row) for row in selected]
                changed += pipeline.insert(source_id, records=records)
            elif effect["event_type"] == "update":
                key_name = mutation["primary_key"]
                for update in mutation["updates"][:max_rows_per_effect]:
                    changed += pipeline.update(
                        source_id,
                        where={key_name: update["key"]},
                        values=_csv_safe_row(update["set"]),
                    )
            elif effect["event_type"] == "delete":
                key_name = mutation["primary_key"]
                for key in mutation["keys"][:max_rows_per_effect]:
                    changed += pipeline.delete(source_id, where={key_name: key})
            else:
                raise ValueError(f"Unsupported mutation event: {effect['event_type']!r}")
        return changed


def _traditional_filter(
    predicate: Mapping[str, Any],
    parameters: Mapping[str, Any],
):
    field = predicate["field"]
    op = predicate["op"]
    expected = predicate.get("value", parameters.get(predicate.get("parameter")))

    def evaluate(row: Mapping[str, Any]) -> bool:
        actual = row[field]
        if op == "eq":
            return actual == expected
        if op == "ge":
            return actual >= expected
        if op == "le":
            return actual <= expected
        if op == "contains":
            return expected in actual
        if op == "contains_any":
            return any(value in actual for value in expected)
        raise ValueError(f"Unsupported traditional predicate operator: {op!r}")

    return evaluate


def _typed_value(text: str, field_type: str, nullable: bool) -> Any:
    if text == "" and (nullable or field_type != "string"):
        return None
    if field_type == "integer":
        return int(text)
    if field_type == "number":
        return float(text)
    if field_type == "boolean":
        if text.lower() not in ("true", "false"):
            raise ValueError(f"Not a boolean: {text!r}")
        return text.lower() == "true"
    if field_type.startswith("json_array"):
        return json.loads(text)
    return text  # string, datetime_utc


def _typed_row(row: Mapping[str, str], types: Mapping[str, str], nullable: set[str]) -> dict[str, Any]:
    return {field: _typed_value(row[field], field_type, field in nullable) for field, field_type in types.items()}


def _csv_safe_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        for key, value in row.items()
    }
