"""Persist the query DAG of each view and reconstruct it on current data sources.

Searchable metadata is written as JSON and the Dataset graph as a cloudpickle payload, so only load files from a
trusted store.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cloudpickle

from palimpzest.core.data.dataset import Dataset
from palimpzest.query.operators.logical import FilteredScan
from palimpzest.semmv.source import compute_schema_fingerprint
from palimpzest.semmv.versioning import canonical_json
from palimpzest.utils.hash_helpers import hash_for_id

QUERY_FORMAT_VERSION = 6


@dataclass(frozen=True)
class QueryNodeMetadata:
    """Comparable metadata for one node in a logical query DAG."""

    node_id: str  # unique within the DAG, e.g. "n0"
    operator_name: str  # logical operator name, e.g. "FilteredScan"
    input_node_ids: list[str]
    depends_on: list[str]  # fields the operator reads
    input_schema: str  # schema fingerprint
    output_schema: str  # schema fingerprint
    structural_params: dict[
        str, Any
    ]  # e.g. limit, project_cols, filter_kind
    semantic_params: dict[
        str, str
    ]  # natural-language parameters, e.g. predicate, desc, instruction


@dataclass(frozen=True)
class QueryMetadata:
    """Comparable description of a logical query DAG."""

    source_ids: list[str]  # sorted source dataset ids
    source_schema_fingerprints: dict[
        str, str
    ]  # source dataset id -> schema fingerprint
    output_schema_fingerprint: str
    nodes: list[QueryNodeMetadata]  # in source-first order
    output_node_id: str
    structure_fingerprint: str  # fingerprint of the DAG structure, excluding semantic text

    @property
    def source_id(self) -> str:
        """Return the only source id for a single-source query."""
        if len(self.source_ids) != 1:
            raise ValueError("This stored query has multiple source ids.")
        return self.source_ids[0]

    def __post_init__(self) -> None:
        """Reject malformed DAG metadata when it is recorded or loaded."""
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("QueryMetadata contains duplicate node ids.")
        if self.output_node_id not in set(node_ids):
            raise ValueError("QueryMetadata output_node_id does not exist.")
        unknown_inputs = {
            input_id for node in self.nodes for input_id in node.input_node_ids if input_id not in set(node_ids)
        }
        if unknown_inputs:
            raise ValueError(f"QueryMetadata contains unknown input node ids: {sorted(unknown_inputs)}.")

    @property
    def nodes_by_id(self) -> dict[str, QueryNodeMetadata]:
        """Return DAG nodes indexed by their local node ids."""
        return {node.node_id: node for node in self.nodes}

    def get_node(self, node_id: str) -> QueryNodeMetadata:
        """Return one DAG node, raising KeyError when it is absent."""
        return self.nodes_by_id[node_id]

    @property
    def operator_names(self) -> list[str]:
        """Derive the source-first operator sequence from DAG nodes."""
        return [node.operator_name for node in self.nodes]

    @property
    def query_fingerprint(self) -> str:
        """Identify the complete query, including its semantic parameters."""
        return hash_for_id(canonical_json(asdict(self)))


@dataclass(frozen=True)
class StoredQuery:
    """A persisted query: its id and its DAG metadata."""

    query_id: str
    metadata: QueryMetadata
    format_version: int = QUERY_FORMAT_VERSION

    @property
    def source_id(self) -> str:
        return self.metadata.source_id

    @property
    def source_ids(self) -> list[str]:
        return self.metadata.source_ids

    @property
    def source_schema_fingerprints(self) -> dict[str, str]:
        return self.metadata.source_schema_fingerprints

    @property
    def output_schema_fingerprint(self) -> str:
        return self.metadata.output_schema_fingerprint

    @property
    def nodes(self) -> list[QueryNodeMetadata]:
        return self.metadata.nodes

    @property
    def output_node_id(self) -> str:
        return self.metadata.output_node_id

    def get_node(self, node_id: str) -> QueryNodeMetadata:
        return self.metadata.get_node(node_id)

    @property
    def operator_names(self) -> list[str]:
        return self.metadata.operator_names

    @property
    def plan_file(self) -> str:
        return f"{self.query_id}.query.pkl"


class QueryStore:
    """Store Dataset query graphs on disk and rebind them to current sources."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _schema_fingerprint(schema: Any) -> str:
        return compute_schema_fingerprint(schema)

    @staticmethod
    def _walk(query: Dataset) -> list[Dataset]:
        """Return every Dataset node in source-first order."""
        nodes: list[Dataset] = []
        seen: set[int] = set()

        def visit(dataset: Dataset) -> None:
            if id(dataset) in seen:
                return
            seen.add(id(dataset))
            for source in dataset._sources:
                visit(source)
            nodes.append(dataset)

        visit(query)
        return nodes

    @staticmethod
    def _roots(query: Dataset) -> dict[str, Dataset]:
        roots = query._get_root_datasets()
        if not roots:
            raise ValueError("A stored query must have at least one root source.")
        return roots

    def _metadata_path(self, query_id: str) -> Path:
        self._validate_query_id(query_id)
        return self.path / f"{query_id}.json"

    def _plan_path(self, query_id: str) -> Path:
        self._validate_query_id(query_id)
        return self.path / f"{query_id}.query.pkl"

    @staticmethod
    def _validate_query_id(query_id: str) -> None:
        if not query_id or Path(query_id).name != query_id:
            raise ValueError("query_id must be a non-empty file-safe value.")

    def record(self, query: Dataset, *, query_id: str | None = None) -> StoredQuery:
        """Persist any pickleable Dataset query DAG and return its metadata."""
        metadata = self.describe(query)
        query_id = query_id or metadata.query_fingerprint
        stored = StoredQuery(query_id=query_id, metadata=metadata)

        self._write_pickle(self._plan_path(query_id), query)
        self._write_json(self._metadata_path(query_id), asdict(stored))
        return stored

    @classmethod
    def describe(cls, query: Dataset) -> QueryMetadata:
        """Convert a Dataset query to comparable DAG metadata without persisting it."""
        if not isinstance(query, Dataset):
            raise TypeError("query must be a Dataset.")

        roots = cls._roots(query)
        nodes = cls._walk(query)
        node_ids = {id(node): f"n{index}" for index, node in enumerate(nodes)}
        node_metadata = [cls._node_metadata(node, node_ids) for node in nodes]
        return QueryMetadata(
            source_ids=sorted(roots),
            source_schema_fingerprints={
                source_id: cls._schema_fingerprint(root.schema) for source_id, root in sorted(roots.items())
            },
            output_schema_fingerprint=cls._schema_fingerprint(query.schema),
            nodes=node_metadata,
            output_node_id=node_ids[id(query)],
            structure_fingerprint=cls._structure_fingerprint(node_metadata),
        )

    def _write_pickle(self, destination: Path, value: Any) -> None:
        descriptor, temporary_name = tempfile.mkstemp(dir=self.path, prefix=f".{destination.name}.", suffix=".tmp")
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as file:
                cloudpickle.dump(value, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _write_json(self, destination: Path, value: Any) -> None:
        descriptor, temporary_name = tempfile.mkstemp(dir=self.path, prefix=f".{destination.name}.", suffix=".tmp")
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump(value, file, sort_keys=True, ensure_ascii=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def load(self, query_id: str) -> StoredQuery:
        """Load the metadata of a stored query without unpickling its Dataset graph."""
        path = self._metadata_path(query_id)
        if not path.is_file():
            raise FileNotFoundError(f"Stored query does not exist: {path}")
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
        format_version = payload.get("format_version")
        if format_version != QUERY_FORMAT_VERSION:
            raise ValueError(f"Unsupported query format version: {format_version}.")

        metadata_payload = payload["metadata"]
        metadata_payload["nodes"] = [QueryNodeMetadata(**node) for node in metadata_payload["nodes"]]
        return StoredQuery(
            query_id=payload["query_id"],
            metadata=QueryMetadata(**metadata_payload),
            format_version=format_version,
        )

    @classmethod
    def _node_metadata(cls, node: Dataset, node_ids: Mapping[int, str]) -> QueryNodeMetadata:
        operator = node._operator
        semantic_params: dict[str, str] = {}
        structural_params: dict[str, Any] = {}

        if isinstance(operator, FilteredScan):
            filter_condition = operator.filter.filter_condition
            if isinstance(filter_condition, str):
                semantic_params["predicate"] = filter_condition
                structural_params["filter_kind"] = "semantic"
            else:
                structural_params["filter_kind"] = "callable"
                semantic_params["callable_fingerprint"] = cls._callable_fingerprint(
                    operator.filter.filter_fn
                )

        for name in (
            "limit",
            "project_cols",
            "distinct_cols",
            "on",
            "how",
            "k",
            "search_attr",
            "output_attrs",
            "cardinality",
            "agg_func",
            "agg_str",
            "context_id",
        ):
            if hasattr(operator, name):
                structural_params[name] = cls._json_value(getattr(operator, name))

        for name in ("desc", "condition", "instruction", "search_query"):
            value = getattr(operator, name, None)
            if isinstance(value, str) and value:
                semantic_params[name] = value

        group_by_sig = getattr(operator, "group_by_sig", None)
        if group_by_sig is not None:
            structural_params["group_by_sig"] = cls._json_value(group_by_sig.serialize())

        return QueryNodeMetadata(
            node_id=node_ids[id(node)],
            operator_name=operator.logical_op_name(),
            input_node_ids=[node_ids[id(source)] for source in node._sources],
            depends_on=list(operator.depends_on or []),
            input_schema=cls._schema_fingerprint(operator.input_schema),
            output_schema=cls._schema_fingerprint(operator.output_schema),
            structural_params=structural_params,
            semantic_params=semantic_params,
        )

    @staticmethod
    def _json_value(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [QueryStore._json_value(item) for item in value]
        if isinstance(value, dict):
            return {str(key): QueryStore._json_value(item) for key, item in value.items()}
        enum_value = getattr(value, "value", None)
        if isinstance(enum_value, (str, int, float, bool)):
            return enum_value
        return f"{type(value).__module__}.{type(value).__qualname__}"

    @classmethod
    def _callable_fingerprint(cls, function: Any) -> str:
        """Return a repeatable identity for a function and its captured values."""
        code = getattr(function, "__code__", None)
        if code is None:
            payload = {
                "type": f"{type(function).__module__}.{type(function).__qualname__}",
                "state": cls._json_value(getattr(function, "__dict__", {})),
            }
        else:
            closure = getattr(function, "__closure__", None) or ()
            payload = {
                "module": getattr(function, "__module__", None),
                "code": code.co_code.hex(),
                "constants": cls._json_value(code.co_consts),
                "names": list(code.co_names),
                "variables": list(code.co_varnames),
                "defaults": cls._json_value(getattr(function, "__defaults__", None)),
                "closure": cls._json_value([cell.cell_contents for cell in closure]),
            }
        return hash_for_id(canonical_json(payload))

    @staticmethod
    def _structure_fingerprint(nodes: list[QueryNodeMetadata]) -> str:
        # Semantic text is excluded: only the DAG structure is fingerprinted.
        structural_nodes = [
            {
                "node_id": node.node_id,
                "operator_name": node.operator_name,
                "input_node_ids": node.input_node_ids,
                "depends_on": sorted(node.depends_on),
                "input_schema": node.input_schema,
                "output_schema": node.output_schema,
                "structural_params": sorted(node.structural_params.items()),
            }
            for node in nodes
        ]
        return hash_for_id(canonical_json(structural_nodes))

    def reconstruct(
        self,
        query_id: str,
        *,
        sources: Mapping[str, Dataset] | None = None,
        source: Dataset | None = None,
    ) -> Dataset:
        """Load a query DAG and replace its roots with current Dataset instances."""
        stored = self.load(query_id)
        current_sources = self._normalize_sources(stored, sources=sources, source=source)
        self._validate_sources(stored, current_sources)

        plan_path = self.path / stored.plan_file
        if not plan_path.is_file():
            raise FileNotFoundError(f"Stored query plan does not exist: {plan_path}")
        with plan_path.open("rb") as file:
            query = cloudpickle.load(file)
        if not isinstance(query, Dataset):
            raise TypeError("Stored query plan is not a Dataset.")

        if query.is_root:
            return current_sources[stored.source_id]
        query._set_root_datasets(dict(current_sources))
        return query

    def _normalize_sources(
        self,
        stored: StoredQuery,
        *,
        sources: Mapping[str, Dataset] | None,
        source: Dataset | None,
    ) -> dict[str, Dataset]:
        if sources is not None and source is not None:
            raise ValueError("Pass either source or sources, not both.")
        if source is not None:
            if len(stored.source_ids) != 1:
                raise ValueError("Use sources=... to reconstruct a multi-source query.")
            return {stored.source_id: source}
        if sources is None:
            raise ValueError("Current source Dataset instances are required.")
        return dict(sources)

    def _validate_sources(self, stored: StoredQuery, sources: Mapping[str, Dataset]) -> None:
        expected = set(stored.source_ids)
        actual = set(sources)
        if actual != expected:
            raise ValueError(
                "Reconstruction sources do not match the stored query; "
                f"missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}."
            )
        for source_id, dataset in sources.items():
            root_ids = set(dataset._get_root_datasets())
            if root_ids != {source_id}:
                raise ValueError(
                    f"Dataset for source {source_id!r} does not match its root identity; "
                    f"found roots={sorted(root_ids)}."
                )
            actual_schema = self._schema_fingerprint(dataset.schema)
            expected_schema = stored.source_schema_fingerprints[source_id]
            if actual_schema != expected_schema:
                raise ValueError(
                    f"Schema for source {source_id!r} does not match; "
                    f"expected {expected_schema!r}, got {actual_schema!r}."
                )
