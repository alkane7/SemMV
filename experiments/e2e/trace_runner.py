#!/usr/bin/env python3
"""Replay benchmark traces through SemMV under the lazy, eager and history-based maintenance strategies.

Every (trace, strategy) pair is replayed on a fresh pipeline:

1. load the starting tables of the trace;
2. create its preset materialized views, one per (table, semantic template) of ``mv_definitions.json``: built by
   running their filters or, with ``--mv-dir``, loaded from saved decisions without LLM calls;
3. send every event at its scheduled arrival time. A mutation is applied once and maintained as the strategy
   decides. A query runs through SemMV: validation finds the views it can use, and the optimizer chooses full
   reuse, partial reuse or no reuse by cost;
4. wait for the maintenance already decided, check every current view against its table, and write one JSON per
   (trace, strategy) and one folder per event (see profiling.py).

The reference results of a trace decide nothing: they verify the data state and the result rows of each query.

Stages (``--start``):
  history    (default) start from the pre-History tables and replay the History stage, then the Execution stage.
  execution  replay the Execution stage only, from the saved views of ``--mv-dir`` and the History statistics of
             ``--history-dir``.

LLM back ends (``--llm``) for the filter calls and the row judge of partial reuse:
  vllm    (default) the model ``--model-id`` on the OpenAI-compatible server at ``--base-url``.
  labels  every call is answered from the benchmark labels after a simulated delay. Validation still uses the
          embedding model and the relation judge on the server unless ``--fake-validation`` is given.

Examples:
  python trace_runner.py --llm vllm --traces A2 --strategies history --policy mintime --run-dir runs/a2
  python trace_runner.py --llm labels --fake-validation --traces A1 --strategies history --run-dir runs/smoke
  python trace_runner.py --summarize runs/a2                                # table of an existing run
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # benchmark.py, profiling.py, activity.py
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import palimpzest  # noqa: E402
from benchmark import TraceBenchmark, _traditional_filter  # noqa: E402
from palimpzest.constants import Model  # noqa: E402
from palimpzest.query.processor.config import QueryProcessorConfig  # noqa: E402
from palimpzest.semmv.config import SemMVConfig  # noqa: E402
from palimpzest.semmv.mv import (  # noqa: E402
    AutoMaintenanceSelector,
    LazyMaintenanceSelector,
    MaintenanceTimingMode,
    MaterializedViewPipeline,
    PrototypeDeltaMaintenanceSelector,
)
from palimpzest.semmv.mv.view_access import ViewMaintenanceUnavailableError  # noqa: E402
from palimpzest.semmv.reuse.types import SemanticRelation  # noqa: E402
from palimpzest.semmv.source import load_source_snapshot  # noqa: E402

import profiling  # noqa: E402

STRATEGIES = {
    "eager": (PrototypeDeltaMaintenanceSelector, MaintenanceTimingMode.LATENCY_FIRST),
    "lazy": (LazyMaintenanceSelector, MaintenanceTimingMode.COST_FIRST),
    "history": (AutoMaintenanceSelector, MaintenanceTimingMode.ADAPTIVE),
}
STAGES = ("history", "execution")
# Catalog entry that supplies the price, speed and quality figures of the model; the calls go to the local server.
PZ_CATALOG_MODEL = "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo"
def catalog_model_specs(catalog_model: str = PZ_CATALOG_MODEL) -> dict:
    """Return the model card of ``catalog_model`` from Palimpzest's model catalog, without its provider."""
    from palimpzest.utils.model_info_helpers import ModelMetricsManager

    specs = ModelMetricsManager().get_model_metrics(catalog_model)
    if not specs:
        raise SystemExit(f"palimpzest's model catalog has no entry {catalog_model!r}")
    keep = ("usd_per_input_token", "usd_per_output_token", "seconds_per_output_token", "MMLU_Pro_score",
            "is_text_model", "is_vision_model", "is_audio_model", "is_reasoning_model", "is_llama_model",
            "is_embedding_model")
    return {key: specs[key] for key in keep if key in specs}


MODEL_SPECS = catalog_model_specs()
PRICES = {"usd_per_input_token": MODEL_SPECS["usd_per_input_token"],
          "usd_per_output_token": MODEL_SPECS["usd_per_output_token"], "source": PZ_CATALOG_MODEL}


def token_cost(input_tokens: float, output_tokens: float) -> float:
    return input_tokens * PRICES["usd_per_input_token"] + output_tokens * PRICES["usd_per_output_token"]


# ------------------------------------------------------------------ LLM calls


class LLMLedger(logging.Handler):
    """Count calls, tokens, cost, retries and failures of LLM calls.

    As a logging handler it collects the errors Palimpzest logs for a failed request or an unparsable answer,
    both of which Palimpzest treats as "not passed".
    """

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        # Not named ``lock``: logging.Handler holds its own ``lock`` around emit().
        self.counts_lock = threading.Lock()
        self.calls = self.input_tokens = self.output_tokens = self.retries = 0
        self.errors: list[str] = []        # failed requests: no answer at all
        self.parse_errors: list[str] = []  # answered, but not parsable

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        with self.counts_lock:
            (self.parse_errors if message.startswith("Error parsing") else self.errors).append(message[:200])

    def add(self, usage) -> None:
        with self.counts_lock:
            self.calls += 1
            self.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    @property
    def cost_usd(self) -> float:
        return token_cost(self.input_tokens, self.output_tokens)

    def snapshot(self) -> dict:
        with self.counts_lock:
            return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                    "cost_usd": self.cost_usd, "retries": self.retries, "errors": len(self.errors),
                    "parse_errors": len(self.parse_errors)}


LEDGER = LLMLedger()
logging.getLogger("palimpzest.query.generators").addHandler(LEDGER)
ORACLE = None  # LabelOracle in labels mode
_CURRENT = threading.local()  # the record a generator thread is evaluating (labels mode)
# Row-judge calls of partial reuse. Queries run one at a time, so a per-query delta is exact.
ROW_LEDGER = LLMLedger()
_ROW_JUDGE = threading.local()  # .active while this thread runs a row judge


class ValidationLedger:
    """Count validation calls and tokens, failed relation prompts and failed counterexample-check calls.

    Both kinds of failure make the query silently skip the view, so they are reported."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = self.input_tokens = self.output_tokens = self.failed_relation_calls = 0
        self.failed_witness_calls = 0
        self.errors: list[str] = []

    def snapshot(self) -> dict:
        with self.lock:
            return {"calls": self.calls, "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens, "failed_relation_calls": self.failed_relation_calls,
                    "failed_witness_calls": self.failed_witness_calls}


VALIDATION = ValidationLedger()


class Heartbeat:
    """Print ``status()`` every ``every`` seconds while the ``with`` block runs (0: off); None prints nothing."""

    def __init__(self, every: float, status) -> None:
        self.every, self.status = every, status
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "Heartbeat":
        if self.every and self.every > 0:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            try:
                text = self.status()
            except Exception as exc:  # noqa: BLE001 - progress must never break a run
                text = f"      (progress unavailable: {type(exc).__name__}: {exc})"
            if text:
                print(text, flush=True)

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def install_llm(args, benchmark_root: Path) -> None:
    """Wrap litellm.completion: timeout and retries with backoff (vllm) or label answers (labels)."""
    import litellm

    from palimpzest.query.generators import generators

    original = getattr(litellm.completion, "_trace_original", litellm.completion)
    retryable = (litellm.RateLimitError, litellm.Timeout, litellm.APIConnectionError)
    global ORACLE
    oracle = ORACLE = LabelOracle(benchmark_root) if args.llm == "labels" else None

    def completion(*call_args, **kwargs):
        row_judge = getattr(_ROW_JUDGE, "active", False)
        ledger = ROW_LEDGER if row_judge else LEDGER
        if oracle is not None:
            # Simulated output length: a bare TRUE / FALSE for the row judge, a short answer for a filter.
            response = oracle.answer(kwargs.get("messages", ()), args.labels_delay_secs,
                                     output_tokens=2 if row_judge else 40)
            ledger.add(response.usage)
            return response
        kwargs.setdefault("timeout", args.llm_timeout_secs)
        for attempt in range(args.llm_retries + 1):
            try:
                response = original(*call_args, **kwargs)
                ledger.add(getattr(response, "usage", None))
                return response
            except retryable:
                if attempt == args.llm_retries:
                    raise
                with LEDGER.counts_lock:
                    LEDGER.retries += 1
                time.sleep(min(30.0, 2.0**attempt) * (0.5 + random.random()))
        raise AssertionError("unreachable")

    completion._trace_original = original
    litellm.completion = completion

    if oracle is not None:  # remember which record each generator thread evaluates
        generator_call = getattr(generators.Generator.__call__, "_trace_original", generators.Generator.__call__)

        def call(self, candidate, *call_args, **kwargs):
            _CURRENT.record = candidate
            try:
                return generator_call(self, candidate, *call_args, **kwargs)
            finally:
                _CURRENT.record = None

        call._trace_original = generator_call
        generators.Generator.__call__ = call


class LabelOracle:
    """Answer a filter prompt with the benchmark label of (record, template)."""

    def __init__(self, benchmark_root: Path) -> None:
        catalog = json.loads((benchmark_root / "data" / "table_catalog.json").read_text(encoding="utf-8"))
        self.predicates: list[tuple[str, str, str]] = []   # (predicate text, table_key, template_id)
        self.labels: dict[str, dict[str, dict[str, str]]] = {}
        self.primary_keys: dict[str, str] = {}
        for table_key, table in catalog.items():
            directory = benchmark_root / table["directory"]
            templates = json.loads((directory / "operator_templates.json").read_text(encoding="utf-8"))
            for template in templates["templates"]:
                self.predicates.append((template["semantic_spec"]["predicate"], table_key, template["template_id"]))
            with (directory / "semantic_labels.csv").open(encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                key = reader.fieldnames[0]
                self.labels[table_key] = {row[key]: row for row in reader}
            self.primary_keys[table_key] = table["primary_key"]
        self.predicates.sort(key=lambda item: -len(item[0]))  # longest match first
        self.by_predicate = {text: (table_key, template_id) for text, table_key, template_id in self.predicates}
        self._positives: dict[tuple[str, str], frozenset[str]] = {}

    def label(self, table_key: str, template_id: str, row_id: str) -> bool:
        return self.labels[table_key].get(str(row_id), {}).get(template_id) == "true"

    def positives(self, table_key: str, template_id: str) -> frozenset[str]:
        key = (table_key, template_id)
        if key not in self._positives:
            self._positives[key] = frozenset(
                row_id for row_id, row in self.labels[table_key].items() if row.get(template_id) == "true")
        return self._positives[key]

    def relation(self, query_predicate: str, view_predicate: str) -> SemanticRelation:
        """Return the query-to-view relation the labels imply (used by --fake-validation)."""
        query, view = self.by_predicate.get(query_predicate), self.by_predicate.get(view_predicate)
        if query is None or view is None or query[0] != view[0]:
            return SemanticRelation.INDEPENDENT
        q, v = self.positives(*query), self.positives(*view)
        if q == v:
            return SemanticRelation.EQUIVALENT
        if q <= v:
            return SemanticRelation.SUBSET
        if q >= v:
            return SemanticRelation.SUPERSET
        if not q & v:
            return SemanticRelation.EXCLUSIVE
        return SemanticRelation.INDEPENDENT

    def answer(self, messages, delay_secs: float, output_tokens: int = 40):
        import litellm

        prompt = "\n".join(
            message.get("content", "") if isinstance(message.get("content"), str)
            else " ".join(block.get("text", "") for block in message.get("content", ()) if isinstance(block, dict))
            for message in messages if isinstance(message, dict)
        )
        table_key, template_id = next(
            ((table, template) for text, table, template in self.predicates if text in prompt), (None, None)
        )
        record = getattr(_CURRENT, "record", None)
        if table_key is None or record is None:
            raise RuntimeError("label oracle could not identify the filter template or record")
        row_id = str(record[self.primary_keys[table_key]])
        passed = self.labels[table_key].get(row_id, {}).get(template_id) == "true"
        time.sleep(delay_secs)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": f"REASONING: label.\nANSWER: {passed}\n---"}}],
            usage={"prompt_tokens": max(1, len(prompt) // 4), "completion_tokens": output_tokens,
                   "total_tokens": max(1, len(prompt) // 4) + output_tokens},
        )


# ------------------------------------------------------- validation and reuse


REUSE_OVERRIDES = ("judge_base_url", "embedding_model", "embedding_device", "execution_judge_model",
                   "reuse_judge_model", "partial_reuse_method")


def semmv_overrides(args) -> dict:
    """SemMVConfig fields set on the command line; the rest keep their defaults."""
    overrides = {name: getattr(args, name) for name in REUSE_OVERRIDES if getattr(args, name, None) is not None}
    if overrides.get("judge_base_url") == "none":
        overrides["judge_base_url"] = None
    algo = reuse_algo_config(args)
    if algo is not None:
        overrides["reuse_algo"] = algo
    return overrides


_REUSE_ALGO: dict = {}


def reuse_algo_config(args):
    """Return the shared ReuseAlgoConfig of the two-sided scan algorithm, with the reranker on --reranker-devices.

    None unless the partial-reuse method is "algo"."""
    if getattr(args, "partial_reuse_method", None) != "algo":
        return None
    cache_dir = getattr(args, "reranker_cache_dir", None)
    key = (args.reranker_devices, args.reranker_token_budget, cache_dir)
    if key not in _REUSE_ALGO:
        from palimpzest.semmv.reuse.algo import DataParallelReranker, ReuseAlgoConfig

        devices = [d.strip() for d in args.reranker_devices.split(",") if d.strip()]
        _REUSE_ALGO[key] = ReuseAlgoConfig(
            scorer=DataParallelReranker(devices=devices, token_budget=args.reranker_token_budget,
                                        cache_dir=cache_dir))
    return _REUSE_ALGO[key]


def configure_reranker(args) -> dict | None:
    """Return the settings of the two-sided scan algorithm for the manifest (None unless the method is "algo")."""
    algo = reuse_algo_config(args)
    if algo is None:
        return None
    return {"devices": list(algo.scorer.devices), "token_budget": args.reranker_token_budget,
            "stop": {k: getattr(algo.stop, k) for k in getattr(algo.stop, "__dataclass_fields__", {})},
            "judge_concurrency": algo.judge_concurrency}


def policy_kwargs(args) -> dict:
    """Return the optimizer policy as config keywords; "default" keeps Palimpzest's default."""
    import palimpzest as pz

    name = getattr(args, "policy", "default")
    return {} if name == "default" else {"policy": {"mintime": pz.MinTime, "mincost": pz.MinCost,
                                                    "maxquality": pz.MaxQuality}[name]()}


def make_reuse_config(args, model, pipeline, source_key: str) -> QueryProcessorConfig:
    return QueryProcessorConfig(
        available_models=[model], progress=False, verbose=False,
        # reuse_model: the row judge of partial reuse sends the same request parameters as a fresh filter.
        semmv=SemMVConfig(enabled=True, source_key=source_key, backend=pipeline.manager, reuse_model=model,
                              **semmv_overrides(args)),
        reasoning_effort=args.reasoning_effort,
        **({} if args.max_workers is None else {"max_workers": args.max_workers}),
        **policy_kwargs(args),
    )


def install_validation_hooks(args) -> None:
    """Instrument validation and partial reuse: cache the embedding model, count validation and row-judge calls.

    Decisions are unchanged, except with --fake-validation: every structural candidate then passes the embedding
    filter and its relation comes from the labels.
    """
    from palimpzest.semmv.operators import _phyannotatedreuse as annotated
    from palimpzest.semmv.reuse import pipeline as reuse_pipeline
    from palimpzest.semmv.reuse.types import RelationMatch
    from palimpzest.semmv.reuse.validation.embedding import EmbeddingCandidateSelector
    from palimpzest.semmv.reuse.validation.relation import RelationJudge, RelationJudgeResult

    if getattr(reuse_pipeline, "_trace_hooks", False):
        return
    reuse_pipeline._trace_hooks = True

    # The SemMV runtime is rebuilt for every query; keep one loaded embedding model per (model, device).
    loaded: dict[tuple[str, str], object] = {}
    embedding_cls = reuse_pipeline.LocalSentenceEmbedding

    def cached_embedding(model_name_or_path: str, device: str = "cpu"):
        key = (model_name_or_path, device)
        if key not in loaded:
            loaded[key] = embedding_cls(model_name_or_path, device)
        return loaded[key]

    reuse_pipeline.LocalSentenceEmbedding = cached_embedding

    create_completion = RelationJudge._create_completion

    def counted_completion(self, **kwargs):
        response = create_completion(self, **kwargs)
        usage = getattr(response, "usage", None)
        with VALIDATION.lock:
            VALIDATION.calls += 1
            VALIDATION.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            VALIDATION.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        return response

    RelationJudge._create_completion = counted_completion

    classify = RelationJudge.classify  # the relation prompt of one view

    def counted_classify(self, expression, view):
        result = classify(self, expression, view)
        if result.error is not None:
            with VALIDATION.lock:
                VALIDATION.failed_relation_calls += 1
                VALIDATION.errors.append(result.error[:200])
        return result

    RelationJudge.classify = counted_classify

    judge_many = RelationJudge.judge_many  # all candidate views of one query, counterexample check included

    def counted_judge_many(self, expression, views, *args, **kwargs):
        results = judge_many(self, expression, views, *args, **kwargs)
        failed = sum((result.witness or {}).get("failed_calls", 0) for result in results)
        if failed:
            with VALIDATION.lock:
                VALIDATION.failed_witness_calls += failed
        return results

    RelationJudge.judge_many = counted_judge_many

    judge = annotated._PhysicalAnnotatedReuse.judge  # the row judge of both partial-reuse methods

    def row_judge(self, candidate):
        _ROW_JUDGE.active = True
        try:
            return judge(self, candidate)
        finally:
            _ROW_JUDGE.active = False

    annotated._PhysicalAnnotatedReuse.judge = row_judge

    if args.fake_validation:
        EmbeddingCandidateSelector.select = lambda self, predicate, views: list(views)
        EmbeddingCandidateSelector.precompute = lambda self, predicates: 0

        def label_relations(self, expression, views, max_workers=24):
            predicate = expression.operator.filter.filter_condition
            results = []
            for view in views:
                relation = ORACLE.relation(predicate, view.filter_node.semantic_params.get("predicate", ""))
                results.append(RelationJudgeResult(match=RelationMatch(view=view, relation=relation), claimed=relation,
                                                   reason="label oracle (--fake-validation)", output={}))
            return results

        RelationJudge.judge_many = label_relations


def preflight_validation(args) -> list[str]:
    """Return the problems that would make validation fail silently (unreachable judge, missing model or device)."""
    import requests

    semmv = SemMVConfig(**semmv_overrides(args))
    problems: list[str] = []
    devices = []
    if True:  # embeddings are always local
        if str(semmv.embedding_model).startswith("/") and not Path(str(semmv.embedding_model)).exists():
            problems.append(f"embedding model path does not exist: {semmv.embedding_model}")
        devices.append(semmv.embedding_device)
    if semmv.partial_reuse_method == "algo":
        cache_dir = getattr(args, "reranker_cache_dir", None)
        if cache_dir and not Path(cache_dir).is_dir():
            problems.append(f"--reranker-cache-dir {cache_dir} (algo partial reuse) does not exist; "
                            "use --partial-reuse-method baseline or install the reranker")
        devices += [d.strip() for d in (getattr(args, "reranker_devices", None) or DEFAULT_RERANKER_DEVICES).split(",")]
    cuda = sorted({d for d in devices if d.startswith("cuda")})
    if cuda:
        try:
            import torch

            for device in cuda:
                index = int(device.split(":")[1]) if ":" in device else 0
                if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                    problems.append(f"device {device} is not available")
        except ImportError:
            problems.append("torch is not installed (local embedding / reranker)")
    if semmv.judge_base_url is None:
        problems.append("--judge-base-url none: this runner needs an OpenAI-compatible judge endpoint")
    else:
        url = semmv.judge_base_url.rstrip("/") + "/models"
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            served = {item["id"] for item in response.json().get("data", [])}
        except Exception as exc:  # noqa: BLE001 - reported as a preflight problem
            problems.append(f"judge endpoint {url} is unreachable: {type(exc).__name__}: {exc}")
        else:
            missing = sorted({str(semmv.execution_judge_model), semmv.reuse_judge_model} - served)
            if missing:
                problems.append(f"judge endpoint does not serve {missing}; it serves {sorted(served)}")
    return problems


def create_model(args) -> Model:
    base_url = args.base_url.rstrip("/")
    if args.llm == "vllm":
        import requests

        response = requests.get(f"{base_url}/models", timeout=30)
        response.raise_for_status()
        served = [item["id"] for item in response.json().get("data", [])]
        if args.model_id not in served:
            raise SystemExit(f"model {args.model_id!r} is not served at {base_url}; served models: {served}")
    return Model(f"openai/{args.model_id}", api_base=base_url, model_specs=MODEL_SPECS, max_tokens=args.max_tokens)


# ----------------------------------------------------------------- one replay


def mv_filter_key(table_key: str, template_id: str) -> tuple[str, str]:
    return (table_key, template_id)


def query_key(event: dict) -> tuple[str, str]:
    return mv_filter_key(event["table_key"], event["query_plan"]["node_bindings"]["semantic_filter"]["template_id"])


def load_view_rows(pipeline, view_id: str, primary_key: str) -> dict[str, dict]:
    """Return the stored rows of one view (source fields plus the decision) by primary key."""
    import sqlite3

    with sqlite3.connect(pipeline.storage.db_path) as connection:
        rows = connection.execute(
            "SELECT row_json FROM materialized_view_rows WHERE view_id = ?", (view_id,)).fetchall()
    decoded = (json.loads(row[0]) for row in rows)
    return {str(row[primary_key]): row for row in decoded}


def stored_view_rows(pipeline, view_id: str, primary_key: str, decision_field: str) -> dict[str, bool]:
    """Return the stored decision of every row of one view by primary key."""
    return {key: bool(row.get(decision_field)) for key, row in load_view_rows(pipeline, view_id, primary_key).items()}


def result_check(result: set[str], reference: dict) -> dict:
    """Compare result row ids with the reference positives, excluding uncertain, unknown and unlabeled rows."""
    positive = {str(v) for v in reference.get("positive_row_ids", ())}
    excluded = {str(v) for name in ("uncertain_row_ids", "unknown_row_ids", "unlabeled_reference_row_ids")
                for v in reference.get(name, ())}
    false_positive = result - positive - excluded
    false_negative = (positive - excluded) - result
    true_positive = (result & positive) - excluded
    return {
        "result_rows": len(result), "reference_positive": len(positive), "excluded": len(excluded & result),
        "true_positive": len(true_positive), "false_positive": len(false_positive),
        "false_negative": len(false_negative),
        "exact": not false_positive and not false_negative,
        "false_positive_ids": sorted(false_positive)[:20], "false_negative_ids": sorted(false_negative)[:20],
    }


def reference_check(benchmark: TraceBenchmark, event: dict, reference: dict, rows: dict[str, dict] | None,
                    decision_field: str | None, source_rows: int, result_keys: set[str] | None = None) -> dict:
    """Compare the data state and the result of one query with its reference.

    The result is ``result_keys`` when given; otherwise, when ``rows`` (the rows of the reused view) is given, the
    rows whose stored decision is True and that pass the query's traditional conditions.
    """
    check = {"active_rows": source_rows, "active_rows_expected": reference.get("active_row_count"),
             "data_state_ok": source_rows == reference.get("active_row_count")}
    if result_keys is not None:
        check.update(result_check(result_keys, reference))
        return check
    if rows is None:
        return check
    plan = event["query_plan"]
    conditions = {c["id"]: c["predicate"] for c in benchmark._condition_catalogs[event["table_key"]]["conditions"]}
    filters = [_traditional_filter(conditions[cid], plan["parameters"])
               for cid in plan["node_bindings"].get("traditional_conditions", {}).get("condition_ids", [])
               if conditions[cid]["op"] != "always"]
    candidates = {key for key, row in rows.items() if all(f(row) for f in filters)}
    result = {key for key in candidates if row_decision(rows[key], decision_field)}
    check.update({
        "candidates": len(candidates), "candidates_expected": reference.get("traditional_candidate_count"),
        "candidates_ok": len(candidates) == reference.get("traditional_candidate_count"),
    })
    check.update(result_check(result, reference))
    return check


def row_cost(views: dict, key: tuple[str, str], fallback: float) -> float:
    """Estimate the per-row filter cost of a fresh run of ``key``: the build cost per row of its own view,
    else the mean over the views of the same table, else ``fallback``."""
    if key in views:
        return views[key]["cost_per_row_usd"]
    same_table = [v["cost_per_row_usd"] for k, v in views.items() if k[0] == key[0]]
    return sum(same_table) / len(same_table) if same_table else fallback


def row_decision(row: dict, decision_field: str | None) -> bool:
    return bool(row.get(decision_field))


def mv_groups(benchmark: TraceBenchmark) -> dict[tuple[str, str], list[dict]]:
    """Group the view definitions of a trace by (table, semantic template); each group becomes one view."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for candidate in benchmark.mv_candidates:
        key = mv_filter_key(candidate["query"]["table_key"], candidate["query"]["template_id"])
        groups.setdefault(key, []).append(candidate)
    return groups


REPO_BENCHMARK_ROOT = HERE.parents[1] / "benchmark"  # the benchmark shipped with this repository
DEFAULT_RERANKER_DEVICES = "cuda:0"
DEFAULT_MAX_TOKENS = 1024  # output token limit of every filter call
# Prompt of every filter call; saved views, History statistics and the run must use the same value.
DEFAULT_REASONING_EFFORT = "disable"
DEFAULT_TRACES_DIR = "trace"


def find_benchmark_root(explicit: Path | None) -> Path | None:
    """Return --benchmark-root, else the benchmark of this repository, else None."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    return REPO_BENCHMARK_ROOT if (REPO_BENCHMARK_ROOT / "suite.json").is_file() else None


def data_dir(root: Path) -> Path:
    """Return the folder that holds the table catalog named by suite.json."""
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    return (root / suite["table_catalog"]).parent


def load_trace(root: Path, trace_id: str, traces_dir: str) -> TraceBenchmark:
    """Load the trace from ``<root>/<traces_dir>/<folder>``; suite.json names the folder."""
    benchmark = TraceBenchmark(root, trace_id)
    benchmark.trace_dir = root / traces_dir / Path(benchmark.descriptor["directory"]).name
    if not (benchmark.trace_dir / "mv_definitions.json").is_file():
        raise FileNotFoundError(f"trace {trace_id}: no mv_definitions.json in {benchmark.trace_dir}")
    return benchmark


def mv_root_rows(query) -> list[dict]:
    """Return every row of the query's single root table, in table order."""
    (root,) = query._get_root_datasets().values()
    return [dict(root[index]) for index in range(len(root))]


# Start stage of a replay -> the state a saved view must hold.
MV_STATES = {"history": "pre_history", "execution": "execution_start"}


def mv_run_dir(directory: Path, llm: str, traces_dir: str, trace: str, run_index: int,
               start: str = "history") -> Path:
    """Return the folder of the saved views: run<k>/ (pre-History) or run<k>/execution/ (Execution start)."""
    folder = Path(directory) / llm / traces_dir / trace / f"run{run_index}"
    return folder / "execution" if start == "execution" else folder


def mv_file(directory: Path, llm: str, traces_dir: str, trace: str, run_index: int, name: str,
            start: str = "history") -> Path:
    return mv_run_dir(directory, llm, traces_dir, trace, run_index, start) / f"{name}.json"


def mv_traces_dir(args) -> str:
    """Return the trace folder name the saved views were built from (--mv-traces-dir, default --traces-dir)."""
    return getattr(args, "mv_traces_dir", None) or args.traces_dir


def load_mv_store(directory: Path, llm: str, traces_dir: str, trace: str, run_index: int,
                  start: str = "history") -> dict[str, dict]:
    """Load the saved views of one trace, run and start state, by view name."""
    folder = mv_run_dir(directory, llm, traces_dir, trace, run_index, start)
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    if not files:
        hint = "the Execution-start state" if start == "execution" else "the pre-History state"
        raise FileNotFoundError(f"no saved MVs for {trace} ({llm}, {traces_dir}, run{run_index}, start {start}) "
                                f"in {folder}; --mv-dir must hold {hint}")
    saved = {}
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("traces_dir") != traces_dir:
            raise ValueError(f"{path} was built from {document.get('traces_dir')!r}, not {traces_dir!r}")
        if document.get("state", "pre_history") != MV_STATES[start]:
            raise ValueError(f"{path} holds the {document.get('state', 'pre_history')} state, "
                             f"not {MV_STATES[start]}")
        document["file"] = str(path)
        saved[document["name"]] = document
    return saved


# ------------------------------------------------------------------ History statistics
# The workload statistics of the maintenance policies: three SQLite tables of the pipeline, exported per view.

HISTORY_FORMAT = 1
HISTORY_TABLES = {
    "view_workload_windows": ("window_id", "reuse_count", "update_count", "maintenance_count",
                              "reuse_saving_usd", "maintenance_cost_usd", "reexecution_cost_usd",
                              "reuse_cost_usd"),
    "view_reuse_events": ("window_id", "query_execution_id", "reexecution_cost_usd", "reuse_cost_usd",
                          "relation", "strategy", "metadata_json"),
    "view_maintenance_events": ("window_id", "action", "updates_covered", "cost_usd", "latency_secs",
                                "rows_written", "reason"),
}
# Settings that change what the statistics mean; Execution must use the same ones.
HISTORY_SETTINGS = ("llm", "max_tokens", "reasoning_effort", "reuse", "partial_reuse_method",
                    "workload_window_size", "workload_history_windows")


def history_file(directory: Path, llm: str, traces_dir: str, trace: str) -> Path:
    return Path(directory) / llm / traces_dir / trace / "history.json"


def export_history(pipeline, names: dict[str, str]) -> dict:
    """Return the History statistics of every view, by view name, and the open workload window."""
    import sqlite3

    manager = pipeline.manager
    views: dict[str, dict] = {name: {table: [] for table in HISTORY_TABLES} for name in names.values()}
    with sqlite3.connect(pipeline.storage.db_path) as connection:
        for table, columns in HISTORY_TABLES.items():
            order = "window_id" if table == "view_workload_windows" else "event_id"
            for view_id, *values in connection.execute(
                    f"SELECT view_id, {', '.join(columns)} FROM {table} ORDER BY {order}"):
                if view_id in names:
                    views[names[view_id]][table].append(dict(zip(columns, values)))
    for name, tables in views.items():
        tables["maintenance_count"] = sum(row["maintenance_count"] for row in tables["view_workload_windows"])
    return {"window_id": manager.workload_window_id,
            "queries_in_current_window": manager.queries_in_current_window, "views": views}


def import_history(pipeline, names: dict[str, str], document: dict) -> None:
    """Load exported History statistics into a fresh pipeline, matching views by name."""
    import sqlite3

    manager = pipeline.manager
    ids = {name: view_id for view_id, name in names.items()}
    if set(ids) != set(document["views"]):
        raise ValueError(f"History statistics are for MVs {sorted(document['views'])}, "
                         f"this run has {sorted(ids)}")
    with sqlite3.connect(pipeline.storage.db_path) as connection:
        for name, tables in document["views"].items():
            for table, columns in HISTORY_TABLES.items():
                rows = [(ids[name], *(row[c] for c in columns)) for row in tables[table]]
                if rows:
                    connection.executemany(
                        f"INSERT INTO {table} (view_id, {', '.join(columns)}) "
                        f"VALUES ({', '.join('?' * (len(columns) + 1))})", rows)
    with manager._workload_window_lock:
        manager.reuse_history._window_id = int(document["window_id"])
        manager._queries_in_current_window = int(document["queries_in_current_window"])
    for name, tables in document["views"].items():  # check that the import is complete
        if manager.storage.load_maintenance_count(ids[name]) != tables["maintenance_count"]:
            raise RuntimeError(f"History statistics of {name} were not loaded completely")


def build_views(args, benchmark: TraceBenchmark, pipeline, start: str = "history") -> tuple[dict, dict | None]:
    """Create one view per (table, template): built by its filter or, with ``--mv-dir``, from saved decisions.

    Returns the views and the saved view files (None when the views were built here)."""
    store = (load_mv_store(args.mv_dir, args.llm, mv_traces_dir(args), benchmark.trace_id, args.mv_run, start)
             if getattr(args, "mv_dir", None) else None)
    views: dict[tuple[str, str], dict] = {}
    for key, candidates in mv_groups(benchmark).items():
        name = "+".join(c["mv_id"] for c in candidates)
        query = benchmark.compile_mv_candidate(pipeline, candidates[0])
        before, view_started = LEDGER.snapshot(), time.perf_counter()
        if store is None:
            view = pipeline.create_view(query, name=candidates[0]["mv_id"])
            cost, secs = LEDGER.snapshot()["cost_usd"] - before["cost_usd"], time.perf_counter() - view_started
        else:
            saved = store.get(name)
            if saved is None and mv_traces_dir(args) != args.traces_dir:
                # Saved under another trace folder's view names: match by (table, template) instead.
                same = [d for d in store.values() if (d["table_key"], d["template_id"]) == key]
                saved = same[0] if len(same) == 1 else None
                if saved is not None and saved["predicate"] != candidates[0]["query"]["predicate"]:
                    raise ValueError(f"{saved['file']}: predicate differs from MV {name} of {args.traces_dir}")
            if saved is None:
                folder = mv_run_dir(args.mv_dir, args.llm, mv_traces_dir(args), benchmark.trace_id, args.mv_run, start)
                raise KeyError(f"{benchmark.trace_id}: MV {name} is not in the MV store ({folder})")
            if (saved["table_key"], saved["template_id"]) != key:
                raise ValueError(f"{saved['file']}: MV {name} has a different table / template")
            if saved.get("max_tokens", 512) != args.max_tokens:
                raise ValueError(f"{saved['file']}: MV {name} was built with max_tokens {saved.get('max_tokens', 512)}, "
                                 f"this run uses {args.max_tokens}; rebuild the MV store "
                                 "(or a new --out) so MVs, maintenance and queries answer alike")
            if saved.get("reasoning_effort", "default") != args.reasoning_effort:
                raise ValueError(f"{saved['file']}: MV {name} was built with reasoning_effort "
                                 f"{saved.get('reasoning_effort', 'default')!r}, this run uses {args.reasoning_effort!r}; "
                                 "rebuild the MV store so MVs, maintenance and queries use one prompt")
            view = pipeline.create_view(query, name=candidates[0]["mv_id"],
                                        decisions={k: bool(d) for k, d in saved["decisions"]})
            if view.source_versions.get(saved["source_id"]) != saved["source_version"]:
                raise ValueError(f"{saved['file']}: the table differs from the one the MV was built on "
                                 "(source version mismatch); rebuild the MV store")
            # Price the saved token counts with the prices of this run.
            usage = saved["build"]["llm"]
            cost, secs = token_cost(usage["input_tokens"], usage["output_tokens"]), saved["build"]["secs"]
        views[key] = {"view": view, "mv_ids": [c["mv_id"] for c in candidates], "rows": view.row_count,
                      "build_cost_usd": cost, "build_secs": secs, "cost_per_row_usd": cost / max(1, view.row_count)}
    return views, store


def replay(args, benchmark: TraceBenchmark, strategy: str, config: QueryProcessorConfig, state: Path,
           history: dict | None = None) -> dict:
    """Replay one trace under one strategy from stage ``args.start`` to stage ``args.stop`` and return the result.

    ``history`` holds the statistics to import when the replay starts at Execution. A replay that stops after
    History returns its statistics under "history_export".
    """
    selector_cls, timing = STRATEGIES[strategy]
    model = config.available_models[0]
    start, stop = args.start, args.stop
    events = []
    if start == "history":
        events += [("history", e) for e in benchmark.history_prefix(args.max_history_queries)]
    if stop == "execution":
        events += [("execution", e) for i, e in enumerate(benchmark.execution_events())
                   if args.max_execution_events is None or i < args.max_execution_events]
    references = {stage: {} for stage in STAGES}
    for stage in STAGES:
        rows = benchmark.history_reference_results() if stage == "history" else benchmark.execution_reference_results()
        for row in rows:
            references[stage][row["query_instance_id"]] = row
    llm_before = LEDGER.snapshot()
    started = time.perf_counter()

    with MaterializedViewPipeline(
        state / "state", selector=selector_cls(), maintenance_timing_mode=timing, query_config=config,
        workload_window_size=args.workload_window_size, workload_history_windows=args.workload_history_windows,
    ) as pipeline:
        if start == "execution":
            benchmark.register_execution_sources(pipeline, state / "sources")
        else:
            benchmark.register_history_sources(pipeline, state / "sources")

        views, store = build_views(args, benchmark, pipeline, start)
        build_info = None if store is None else {
            "mv_dir": str(mv_run_dir(args.mv_dir, args.llm, mv_traces_dir(args), benchmark.trace_id, args.mv_run, start)),
            "run": args.mv_run,
            "llm": {n: d["build"]["llm"] for n, d in store.items()}}
        mean_row_cost = sum(v["cost_per_row_usd"] for v in views.values()) / max(1, len(views))
        names = {info["view"].view_id: "+".join(info["mv_ids"]) for info in views.values()}
        if history is not None:
            import_history(pipeline, names, history)
        pipeline.reset_maintenance_experiment_metrics()
        llm_measured = LEDGER.snapshot()
        row_measured, validation_measured = ROW_LEDGER.snapshot(), VALIDATION.snapshot()

        coordinator = pipeline.manager.view_access_coordinator
        queries, changed_rows = [], Counter()
        # The reuses the optimizer selected, captured where the pipeline records them.
        applied: list[dict] = []
        record_rewrite = pipeline.manager.record_rewrite_estimate

        def observed_rewrite(view_id, estimate, **kwargs):
            applied.append({"view": names.get(view_id, view_id), "relation": kwargs.get("relation"),
                            "strategy": kwargs.get("strategy"),
                            "reexecution_estimate_usd": estimate.reexecution_cost_usd,
                            "reuse_estimate_usd": estimate.reuse_cost_usd})
            return record_rewrite(view_id, estimate, **kwargs)

        pipeline.manager.record_rewrite_estimate = observed_rewrite
        replay_started = time.perf_counter()

        def progress(index: int, stage: str, text: str) -> None:
            elapsed = time.perf_counter() - replay_started
            print(f"   [{index + 1}/{len(events)} {stage} {elapsed:5.0f}s] {text}", flush=True)

        def maintenance_status() -> str | None:
            """Name the views that maintenance is refreshing and those still queued (None when idle)."""
            worker = pipeline.maintenance_worker
            running = sorted(names.get(v, v) for v in list(worker._running_view_ids))
            queued = sorted({names.get(v, v) for work in list(worker._pending_by_source.values())
                             for v in work.view_update_counts} - set(running))
            if not running and not queued:
                return None
            return f"maintenance running {','.join(running) or '-'}, queued {','.join(queued) or '-'}"

        def event_status(index: int, stage: str, what: str):
            """Return a status function for one event: elapsed time, LLM calls and maintenance since it started."""
            started_at = time.perf_counter()
            calls0, judge0, valid0 = LEDGER.snapshot()["calls"], ROW_LEDGER.snapshot()["calls"], VALIDATION.snapshot()["calls"]

            def status() -> str:
                maintenance = maintenance_status()
                return (f"      [{index + 1}/{len(events)} {stage}] {what}: {time.perf_counter() - started_at:.0f}s, "
                        f"filter calls +{LEDGER.snapshot()['calls'] - calls0} (query + maintenance), "
                        f"row-judge +{ROW_LEDGER.snapshot()['calls'] - judge0}, "
                        f"validation +{VALIDATION.snapshot()['calls'] - valid0}"
                        + (f"; {maintenance}" if maintenance else ""))
            return status

        def gap_status(index: int, stage: str):
            """Return a status function for the gap before an event; it reports only while maintenance is busy."""
            def status() -> str | None:
                maintenance = maintenance_status()
                return f"      [gap before {index + 1}/{len(events)} {stage}] {maintenance}" if maintenance else None
            return status

        # Each stage has its own clock; an event that arrives while the previous one runs keeps its arrival time.
        stage_origin: dict[str, float] = {}
        timings: list[dict] = []
        deferred: list = []  # per-query bookkeeping, run after the replay and outside every clock
        recorder = profiling.RunRecorder(args, benchmark, strategy, args.node_root, names, PRICES)

        def finish_timing(timing: dict, finished_at: float | None = None) -> dict:
            # finished_at: when the system returned the result, so later bookkeeping is not timed.
            origin = stage_origin[timing["stage"]]
            timing["finish_secs"] = (time.perf_counter() if finished_at is None else finished_at) - origin
            timing["service_secs"] = timing["finish_secs"] - timing["start_secs"]
            timing["latency_secs"] = timing["finish_secs"] - timing["arrival_secs"]
            timings.append(timing)
            return timing

        for index, (stage, event) in enumerate(events):
            if args.arrivals == "offsets":
                if "scheduled_offset_ms" not in event:
                    raise ValueError(f"{stage} event {event.get('event_id')} has no scheduled_offset_ms "
                                     f"(no scheduled offsets); use --arrivals gap")
                origin = stage_origin.setdefault(stage, time.perf_counter())
                arrival_secs = event["scheduled_offset_ms"] / 1000.0 * args.time_scale
                wait = origin + arrival_secs - time.perf_counter()
                if wait > 0:
                    with Heartbeat(args.progress_secs, gap_status(index, stage)):
                        time.sleep(wait)
            else:
                if index and args.event_gap_secs:
                    with Heartbeat(args.progress_secs, gap_status(index, stage)):
                        time.sleep(args.event_gap_secs)
                origin = stage_origin.setdefault(stage, time.perf_counter())
                arrival_secs = time.perf_counter() - origin  # arrives when it starts: no queue
            start_secs = time.perf_counter() - origin
            timing = {"stage": stage, "sequence": event["sequence"], "event_id": event.get("event_id"),
                      "event_type": event["event_type"], "arrival_secs": arrival_secs, "start_secs": start_secs,
                      "queue_secs": max(0.0, start_secs - arrival_secs)}
            node = recorder.begin(index, stage, event, timing, origin)
            if event["event_type"] != "query":
                changed = benchmark.apply_mutation(pipeline, event)
                changed_rows[stage] += changed
                finish_timing(timing)
                recorder.end_mutation(node, changed)
                progress(index, stage, f"{event['event_type']} {event.get('table_key', '')}: {changed} rows"
                         + (f" (queued {timing['queue_secs']:.1f}s)" if timing["queue_secs"] >= 0.5 else ""))
                continue
            key = query_key(event)
            reference = references[stage].get(event["query_plan"]["query_instance_id"], {})
            candidates = reference.get("evaluable_candidate_count", reference.get("active_row_count", 0))
            source_id = benchmark.table_catalog[key[0]]["dataset_id"]
            primary_key = benchmark.table_catalog[key[0]]["primary_key"]
            mv_rows = None
            record = {"stage": stage, "sequence": event["sequence"], "table_key": key[0], "template_id": key[1],
                      "query_instance_id": event["query_plan"]["query_instance_id"], "candidate_rows": candidates,
                      "reused_mv": None, "wait_secs": 0.0, "stale_at_arrival": False, "abandoned": False,
                      "caused_maintenance": 0, "saved_cost_usd": 0.0,
                      "fresh_cost_estimate_usd": candidates * row_cost(views, key, mean_row_cost)}
            metrics_before = len(pipeline.maintenance_metrics)
            blocks_before = coordinator.query_block_stats()
            result_keys = None
            finished_at = None  # set when SemMV returns the result of the query
            with Heartbeat(args.progress_secs, event_status(index, stage, f"query {key[0]}/{key[1]}")):
                if args.reuse == "validation":
                    row_before, validation_before = ROW_LEDGER.snapshot(), VALIDATION.snapshot()
                    applied_before = len(applied)
                    unselected_before = len(pipeline.manager.unselected_reuse_candidates)
                    query_started = time.perf_counter()
                    result = pipeline.run_query(benchmark.compile_event_query(pipeline, event),
                                                config=make_reuse_config(args, model, pipeline, primary_key))
                    finished_at = time.perf_counter()  # everything below is the runner's bookkeeping
                    stats = result.execution_stats
                    plans = [] if stats is None else list(stats.plan_strs.values())
                    reuses = applied[applied_before:]
                    used = sorted({r["view"] for r in reuses})
                    row_after, validation_after = ROW_LEDGER.snapshot(), VALIDATION.snapshot()
                    row_judge_cost = row_after["cost_usd"] - row_before["cost_usd"]
                    # Result rows, cost totals and the reference check wait until after the replay (deferred).
                    recorder.hold_result(node, result, primary_key)
                    record["stats_execution_cost_usd"] = 0.0 if stats is None else stats.total_execution_cost
                    record.update({
                        "reused_mv": "+".join(used) if used else None, "reused_views": used,
                        "reuse_relations": sorted({str(r["relation"]) for r in reuses}), "reuses": reuses,
                        "row_judge_calls": row_after["calls"] - row_before["calls"],
                        "row_judge_cost_usd": row_judge_cost,
                        "validation": {k: validation_after[k] - validation_before[k] for k in validation_after},
                        "wall_secs": finished_at - query_started,
                        "unselected_candidates": len(pipeline.manager.unselected_reuse_candidates) - unselected_before,
                        "plans": plans,
                    })


                    def after_replay(node=node, record=record, result=result, primary_key=primary_key, used=used,
                                     event=event, reference=reference,
                                     source_rows=len(pipeline.source(source_id)) if args.reference_check else None):
                        llm_by_kind = recorder.query_llm_cost(node)
                        execution_cost = llm_by_kind["filter"]["cost_usd"] + llm_by_kind["row_judge"]["cost_usd"]
                        record["llm"] = llm_by_kind
                        record["validation_cost_usd"] = llm_by_kind["validation"]["cost_usd"]
                        record["execution_cost_usd"] = execution_cost
                        if used:
                            record["saved_cost_usd"] = record["fresh_cost_estimate_usd"] - execution_cost
                        if args.reference_check:
                            keys = {str(r.to_dict()[primary_key]) for r in result}
                            record["reference"] = reference_check(benchmark, event, reference, None, None,
                                                                  source_rows, keys)

                    deferred.append(after_replay)
                elif key in views:
                    info = views[key]
                    try:
                        # Like a reusing query, wait for pending maintenance of the view before reading it.
                        with coordinator.query_access({info["view"].view_id}):
                            mv_rows = load_view_rows(pipeline, info["view"].view_id, primary_key)
                        record["reused_mv"] = names[info["view"].view_id]
                        record["reused_views"] = [record["reused_mv"]]
                        record["saved_cost_usd"] = record["fresh_cost_estimate_usd"]
                        pipeline.manager.record_reuse(info["view"].view_id,
                                                      reexecution_cost_usd=record["fresh_cost_estimate_usd"],
                                                      reuse_cost_usd=0.0)
                    except ViewMaintenanceUnavailableError:
                        record["abandoned"] = True  # maintenance failed: the query falls back to fresh
            blocks_after = coordinator.query_block_stats()
            record["wait_secs"] = blocks_after.blocked_secs - blocks_before.blocked_secs
            record["stale_at_arrival"] = blocks_after.stale_read_acquisitions > blocks_before.stale_read_acquisitions
            record["caused_maintenance"] = sum(
                m.refreshed_view_count for m in pipeline.maintenance_metrics[metrics_before:]
                if m.trigger == "query_reuse")
            if args.reference_check and finished_at is None:  # executed queries are checked after the replay
                record["reference"] = reference_check(
                    benchmark, event, reference, mv_rows,
                    info["view"].decision_field if mv_rows is not None else None,
                    len(pipeline.source(source_id)) if mv_rows is None else len(mv_rows), result_keys)
            if args.reuse == "template":  # an executed query advances the workload window itself
                pipeline.manager.record_query_completion()
            finish_timing(timing, finished_at)
            if finished_at is not None:
                # Outside this query's service time, but it can add to the queue time of the next event.
                timing["bookkeeping_after_finish_secs"] = time.perf_counter() - finished_at
                record["bookkeeping_after_finish_secs"] = timing["bookkeeping_after_finish_secs"]
            record.update({k: timing[k] for k in ("arrival_secs", "start_secs", "finish_secs",
                                                  "queue_secs", "service_secs", "latency_secs")})
            queries.append(record)
            recorder.end_query(node, record, reference)
            progress(index, stage, f"query {key[0]}/{key[1]}: "
                     + (f"reused {record['reused_mv']} {','.join(record.get('reuse_relations', ()))}"
                        if record["reused_mv"] else "fresh")
                     + f", {record.get('wall_secs', 0.0):.0f}s (waited {record['wait_secs']:.1f}s"
                     + (f", queued {record['queue_secs']:.1f}s" if record["queue_secs"] >= 0.5 else "")
                     + (f", caused {record['caused_maintenance']} maintenance" if record["caused_maintenance"] else "")
                     + ")")

        flush_started = time.perf_counter()
        with Heartbeat(args.progress_secs, lambda: (f"      [flush {time.perf_counter() - flush_started:.0f}s] "
                                                    f"{maintenance_status() or 'maintenance done'}")):
            outcomes = pipeline.flush_maintenance(raise_errors=False)
        failures = [f"{type(o.error).__name__}: {o.error}" for o in outcomes if o.error is not None]
        for bookkeeping in deferred:  # cost totals and reference check of every query
            bookkeeping()
        pipeline.maintenance_worker.outcomes.clear()

        # Check every view that is current against its source table.
        view_states = {}
        for key, info in views.items():
            view = info["view"]
            source = pipeline.source(benchmark.table_catalog[key[0]]["dataset_id"])
            primary_key = benchmark.table_catalog[key[0]]["primary_key"]
            snapshot = load_source_snapshot(source, primary_key)
            header = pipeline.storage.get_view(view.view_id)
            source_id = benchmark.table_catalog[key[0]]["dataset_id"]
            current = header.source_versions.get(source_id) == snapshot.source_version
            state_info = {"current_at_end": current, "rows_at_end": header.row_count}
            if current:
                stored = stored_view_rows(pipeline, view.view_id, primary_key, view.decision_field)
                source_keys = {str(source[i][primary_key]) for i in range(len(source))}
                state_info["keys_match_source"] = set(stored) == source_keys
                if ORACLE is not None:  # labels mode: every stored decision must equal its label
                    labels = ORACLE.labels[key[0]]
                    wrong = [k for k, d in stored.items() if d != (labels.get(k, {}).get(key[1]) == "true")]
                    state_info["decisions_match_labels"] = not wrong
                    state_info["wrong_decisions"] = len(wrong)
            view_states[names[view.view_id]] = state_info
        history_export = export_history(pipeline, names) if stop == "history" else None
        summary = asdict(pipeline.maintenance_experiment_summary)
        detail = pipeline.maintenance_detail_summary()
        maintenance_events = pipeline.maintenance_events()
        decisions = pipeline.maintenance_decisions()
        profile_summary = recorder.finish(maintenance_events, decisions,
                                          getattr(pipeline, "_experiment_started_monotonic", None))

    llm_after = LEDGER.snapshot()
    row_after, validation_after = ROW_LEDGER.snapshot(), VALIDATION.snapshot()
    per_view = {}
    for info in views.values():
        name, view_id = names[info["view"].view_id], info["view"].view_id
        mine = [e for e in maintenance_events if e["view_id"] == view_id]
        per_view[name] = {
            "rows_at_build": info["rows"], "build_cost_usd": info["build_cost_usd"],
            "reuses": sum(name in q.get("reused_views", ()) for q in queries),
            "refreshes": len(mine), "query_caused": sum(e["query_caused"] for e in mine),
            "rows_evaluated": sum(e["rows_evaluated"] for e in mine),
            "maintenance_cost_usd": sum(e["cost_usd"] for e in mine),
            "decisions": dict(Counter("maintain" if d["maintain"] else "defer"
                                      for d in decisions if d["view_id"] == view_id)),
            **view_states[name],
        }
    return {
        "trace_id": benchmark.trace_id, "strategy": strategy, "reuse": args.reuse,
        "start": start, "stop": stop, "history_loaded": None if history is None else history.get("file"),
        "model_specs": MODEL_SPECS, "prices": PRICES,
        "benchmark_root": str(benchmark.root), "trace_dir": str(benchmark.trace_dir),
        "semmv_overrides": semmv_overrides(args) if args.reuse == "validation" else None,
        "row_judge_model": "the fresh filter's Model object (SemMVConfig.reuse_model)" if args.reuse == "validation" else None,
        "profile": profile_summary, "policy": getattr(args, "policy", "default"),
        "history_accepted_setting_differences": None if history is None else history.get("accepted_setting_differences"),
        "wall_secs": time.perf_counter() - started,
        "event_counts": dict(Counter(f"{stage}:{e['event_type']}" for stage, e in events)),
        "arrivals": {"mode": args.arrivals, "time_scale": args.time_scale,
                     "event_gap_secs": args.event_gap_secs if args.arrivals == "gap" else None},
        "event_timings": timings,
        "changed_rows_by_stage": dict(changed_rows),
        "build": {"views": len(views), "cost_usd": sum(v["build_cost_usd"] for v in views.values()),
                  "secs": sum(v["build_secs"] for v in views.values()), "prebuilt": build_info},
        "per_view": per_view,
        "queries": queries,
        "maintenance_experiment_summary": summary,
        "maintenance_detail_summary": detail,
        "maintenance_events": maintenance_events,
        "maintenance_decisions": decisions,
        "maintenance_failures": failures,
        "llm": {"measured": {k: llm_after[k] - llm_measured[k] for k in llm_after},
                "build": {k: llm_measured[k] - llm_before[k] for k in llm_after},
                "row_judge": {k: row_after[k] - row_measured[k] for k in row_after},
                "validation": {k: validation_after[k] - validation_measured[k] for k in validation_after}},
        **({} if history_export is None else {"history_export": history_export}),
    }


# ------------------------------------------------------------------ summary

COLUMNS = (
    ("trace", "trace"), ("strategy", "strategy"), ("queries", "queries (History+Execution)"),
    ("reused", "queries reusing an MV"), ("rel", "reuse plans: Equivalent / Subset / suPerset / eXclusive"), ("maint", "LLM maintenances"), ("q_caused", "caused by a query"),
    ("llm_rows", "rows evaluated by maintenance"), ("wasted", "evaluated rows never used / overwritten"),
    ("waste%", "wasted share of evaluated rows"), ("maint_$", "maintenance cost"),
    ("saved_$", "re-execution cost saved by reuse"), ("net_$", "saved - maintenance"),
    ("wait_s", "query wait for maintenance"),
    ("queue_s", "query queue time: start - planned arrival (sum)"),
    ("lat_s", "query latency: finish - planned arrival (mean)"), ("stale_rd", "reads finding the MV stale"),
    ("stale_s", "mean staleness (s)"), ("upd/ref", "updates per refresh"),
    ("defer", "update-time defer decisions"), ("failed", "failed maintenance batches"),
    ("llm_err", "failed LLM requests (no answer)"),
    ("parse_err", "unparsable LLM answers (counted as not passed)"),
    ("val_err", "failed relation prompts (validation)"),
    ("wit_err", "failed witness-check calls (validation)"),
    ("data_ok", "table rows == reference active_row_count at every query"),
    ("cand_ok", "MV-answered: traditional candidates == reference count"),
    ("ref_exact", "MV-answered queries whose result equals the reference (evaluable rows)"),
    ("ref_f1", "F1 of MV-answered results vs reference positives"),
    ("ref_fp", "false positives vs reference"), ("ref_fn", "false negatives vs reference"), ("ok", "current MVs equal their source (and the labels, in labels mode)"),
)


def save_history(args, benchmark: TraceBenchmark, strategy: str, result: dict, path: Path) -> None:
    """Write the History statistics of one trace atomically."""
    exported = result["history_export"]
    document = {
        "format": HISTORY_FORMAT, "trace_id": benchmark.trace_id, "traces_dir": args.traces_dir,
        "trace_dir": str(benchmark.trace_dir), "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy, "mv_dir": str(args.mv_dir), "mv_run": args.mv_run,
        "settings": {name: getattr(args, name) for name in HISTORY_SETTINGS}, "prices": PRICES,
        "history_events": result["event_counts"], "arrivals": result["arrivals"],
        "event_gap_secs": args.event_gap_secs,
        "summary": summary_row(result), **exported,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps(document, indent=1, default=str) + "\n", encoding="utf-8")
    partial.replace(path)


def load_history(args, trace: str) -> dict:
    """Load the History statistics of one trace; raises when its settings or prices differ from this run's."""
    path = history_file(args.history_dir, args.llm, args.traces_dir, trace)
    if not path.is_file():
        raise FileNotFoundError(f"no History statistics {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    differing = {name: (document["settings"].get(name), getattr(args, name)) for name in HISTORY_SETTINGS
                 if document["settings"].get(name) != getattr(args, name)}
    # Settings named by --history-setting-exceptions may differ; the differences are recorded in the result.
    allowed = {n.strip() for n in (getattr(args, "history_setting_exceptions", "") or "").split(",") if n.strip()}
    document["accepted_setting_differences"] = {n: v for n, v in differing.items() if n in allowed}
    differing = {n: v for n, v in differing.items() if n not in allowed}
    if differing:
        raise ValueError(f"{path} was made with other settings (saved, this run): {differing}")
    if document["mv_run"] != args.mv_run:
        raise ValueError(f"{path} was made from MV run {document['mv_run']}, this run loads run {args.mv_run}")
    # The statistics hold USD amounts that the history strategy compares with Execution costs.
    saved_prices = {k: (document.get("prices") or {}).get(k) for k in ("usd_per_input_token", "usd_per_output_token")}
    if saved_prices != {k: PRICES[k] for k in saved_prices}:
        raise ValueError(f"{path} records the prices {saved_prices} (None: not recorded), "
                         f"this run prices {PRICES}; regenerate it with a History-only replay")
    document["file"] = str(path)
    return document


def summary_row(result: dict) -> dict:
    s, d = result["maintenance_experiment_summary"], result["maintenance_detail_summary"]
    saved = sum(q["saved_cost_usd"] for q in result["queries"])
    wasted = s["overwritten_maintenance_rows"] + s["never_used_maintenance_rows"]
    evaluated = d["rows_evaluated"]
    return {
        "trace": result["trace_id"], "strategy": result["strategy"], "queries": len(result["queries"]),
        "reused": sum(q["reused_mv"] is not None for q in result["queries"]),
        "rel": relation_counts(result["queries"]),
        "maint": s["maintenance_count"], "q_caused": s["reuse_triggered_maintenance_count"],
        "llm_rows": evaluated, "wasted": wasted, "waste%": 100.0 * wasted / evaluated if evaluated else 0.0,
        "maint_$": s["maintenance_cost_usd"], "saved_$": saved, "net_$": saved - s["maintenance_cost_usd"],
        "wait_s": s["query_blocked_latency_secs"],
        "queue_s": sum(q.get("queue_secs", 0.0) for q in result["queries"]),
        "lat_s": (sum(q.get("latency_secs", 0.0) for q in result["queries"]) / len(result["queries"])
                  if result["queries"] else 0.0),
        "stale_rd": d["stale_mv_read_count"],
        "stale_s": d["mean_staleness_secs"], "upd/ref": d["updates_per_refresh"],
        "defer": d["defer_decision_count"], "failed": len(result["maintenance_failures"]),
        "val_err": result["llm"].get("validation", {}).get("failed_relation_calls", 0),
        "wit_err": result["llm"].get("validation", {}).get("failed_witness_calls", 0),
        "llm_err": result["llm"]["measured"]["errors"] + result["llm"]["build"]["errors"],
        "parse_err": sum(result["llm"][part].get("parse_errors", 0) for part in ("measured", "build", "row_judge")),
        "ok": all(v.get("keys_match_source", True) and v.get("decisions_match_labels", True)
                  for v in result["per_view"].values()),
        **reference_summary(result["queries"]),
    }


def relation_counts(queries: list[dict]) -> str:
    counts = Counter(r for q in queries for r in q.get("reuse_relations", ()))
    return " ".join(f"{letter}{counts[name]}" for letter, name in
                    (("E", "equivalent"), ("S", "subset"), ("P", "superset"), ("X", "exclusive")))


def reference_summary(queries: list[dict]) -> dict:
    checks = [q["reference"] for q in queries if "reference" in q]
    answered = [c for c in checks if "exact" in c]
    with_candidates = [c for c in answered if "candidates_ok" in c]
    tp = sum(c["true_positive"] for c in answered)
    fp = sum(c["false_positive"] for c in answered)
    fn = sum(c["false_negative"] for c in answered)
    return {
        "data_ok": all(c["data_state_ok"] for c in checks) if checks else None,
        "ref_exact": f"{sum(c['exact'] for c in answered)}/{len(answered)}",
        "cand_ok": all(c["candidates_ok"] for c in with_candidates) if with_candidates else None,
        "ref_f1": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
        "ref_fp": fp, "ref_fn": fn,
    }


def render(rows: list[dict]) -> str:
    keys = [key for key, _ in COLUMNS]

    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:.1f}" if abs(value) >= 100 else f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
        return str(value)

    table = [keys] + [[cell(row[key]) for key in keys] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(keys))]
    lines = ["  ".join(c.rjust(widths[i]) for i, c in enumerate(line)) for line in table]
    lines.insert(1, "  ".join("-" * w for w in widths))
    legend = "\n".join(f"  {key:9} {label}" for key, label in COLUMNS if key != label)
    return "\n".join(lines) + "\n\n" + legend


def summarize(run_dir: Path) -> list[dict]:
    rows = [summary_row(json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(run_dir.glob("*/*.json"))]
    order = {name: i for i, name in enumerate(STRATEGIES)}
    rows.sort(key=lambda r: (r["trace"], order.get(r["strategy"], 99)))
    if rows:
        with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def palimpzest_git() -> dict:
    """Return the code revision of the installed package: branch, commit and a hash of uncommitted changes."""
    import hashlib
    import subprocess

    repo = Path(palimpzest.__file__).resolve().parents[2]

    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout

    diff = git("diff", "HEAD")
    info = {"repo": str(repo), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "commit": git("rev-parse", "HEAD").strip(), "dirty_files": git("status", "--porcelain").splitlines(),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None}
    return info


def gpu_memory() -> str:
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return f"unavailable: {exc}"


def state_root(run_dir: Path) -> str:
    """Create and return the folder under the run folder that holds the pipeline state of its replays."""
    path = run_dir / "_state"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


# --------------------------------------------------------------------- main


DEFAULT_MAX_WORKERS = 32  # concurrent LLM calls per operator


def main(argv: list[str] | None = None, *, tool: str = "run") -> int:
    """Run the replays and return the exit status.

    ``tool`` "history" replays the History stage only, from saved pre-History views, and saves its statistics."""
    history_tool = tool == "history"
    parser = argparse.ArgumentParser(description=(sys.modules["__main__"].__doc__ if history_tool else __doc__),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-root", type=Path, default=None,
                        help="folder with suite.json, data/ and the traces (default: benchmark/ of this repository)")
    parser.add_argument("--traces-dir", default=DEFAULT_TRACES_DIR,
                        help=f"trace folder under the benchmark root (default {DEFAULT_TRACES_DIR})")
    parser.add_argument("--traces", help="comma-separated trace ids (default: all in suite.json)")
    if history_tool:
        parser.add_argument("--out", type=Path, required=True,
                            help="History statistics folder (OUT/<llm>/<traces-dir>/<trace>/history.json)")
        parser.add_argument("--strategy", default="eager", choices=sorted(STRATEGIES),
                            help="maintenance policy during History (default eager: every update maintained)")
        parser.add_argument("--force", action="store_true", help="overwrite existing history.json files")
    else:
        parser.add_argument("--strategies", default="eager,lazy,history")
        parser.add_argument("--start", choices=("history", "execution"), default="history",
                            help="history: replay History + Execution from the pre-History MVs; execution: "
                                 "replay Execution only, from the Execution-start MVs of --mv-dir and the History "
                                 "statistics of --history-dir")
        parser.add_argument("--history-dir", type=Path,
                            help="History statistics of the maintenance policies (needed by --start execution)")
    parser.add_argument("--run-dir", type=Path, help="default: runs/<llm>-<timestamp>")
    parser.add_argument("--skip-existing", action="store_true", help="keep (trace, strategy) results already in run-dir")
    parser.add_argument("--summarize", type=Path, metavar="RUN_DIR", help="only print the table of an existing run")
    parser.add_argument("--llm", choices=("vllm", "labels"), default="vllm")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model-id", default="llama-3.3-70b")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="output token limit of filter calls (maintenance, queries; the MVs must match)")
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT, choices=("disable", "default"),
                        help="filter prompt: disable = FILTER_NO_REASONING (default), default = palimpzest's "
                             "reasoning FILTER prompt; the MVs and History statistics must match")
    parser.add_argument("--labels-delay-secs", type=float, default=0.2, help="simulated latency per call (labels)")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help=f"parallel LLM calls per operator (default {DEFAULT_MAX_WORKERS})")
    parser.add_argument("--llm-retries", type=int, default=6)
    parser.add_argument("--llm-timeout-secs", type=float, default=120.0)
    parser.add_argument("--progress-secs", type=float, default=10.0,
                        help="print a progress line every N seconds during a long event, gap or MV build "
                             "(0: off; default 10)")
    parser.add_argument("--arrivals", choices=("offsets", "gap"), default="offsets",
                        help="offsets (default): every event arrives at its scheduled_offset_ms after its "
                             "stage's start; a late event queues FIFO. gap: a fixed "
                             "--event-gap-secs before every event (traces without offsets)")
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="multiply the scheduled offsets (e.g. 0.5 replays twice as fast; default 1)")
    parser.add_argument("--event-gap-secs", type=float, default=1.0,
                        help="with --arrivals gap: idle time between consecutive events")
    parser.add_argument("--workload-window-size", type=int, default=2,
                        help="queries per workload window (default 2, as the pipeline)")
    parser.add_argument("--workload-history-windows", type=int, default=5,
                        help="completed windows the history strategy looks at (default 5, i.e. 10 queries)")
    parser.add_argument("--no-reference-check", dest="reference_check", action="store_false",
                        help="skip comparing query results with the trace references")
    parser.add_argument("--max-history-queries", type=int, help="smoke test: stop History early")
    parser.add_argument("--max-execution-events", type=int, help="smoke test: stop Execution early")
    parser.add_argument("--mv-dir", type=Path,
                        help="create the MVs from saved decisions (DIR/<llm>/<traces-dir>/<trace>/run<k>/) "
                             "instead of building them")
    parser.add_argument("--mv-run", type=int, default=0, help="which saved execution run of the MVs to load")
    parser.add_argument("--mv-traces-dir", default=None,
                        help="trace folder name the MV store under --mv-dir was built from, when it differs from "
                             "--traces-dir default: --traces-dir")
    reuse = parser.add_argument_group("reuse (default: SemMV validation with the SemMVConfig defaults)")
    reuse.add_argument("--reuse", choices=("validation", "template"), default="validation",
                       help="validation: the SemMV path decides reuse; template: same-template rule, no execution")
    reuse.add_argument("--partial-reuse-method", choices=("algo", "baseline"),
                       help="row judging of SUBSET/SUPERSET/EXCLUSIVE reuse (default: baseline with --llm labels, "
                            "so results stay exact; algo with --llm vllm, which needs the reranker)")
    reuse.add_argument("--judge-base-url", help="relation/row judge endpoint (default http://127.0.0.1:8000/v1)")
    reuse.add_argument("--embedding-model", help="embedding model id or local path (default: SemMVConfig, BAAI/bge-large-en-v1.5)")
    reuse.add_argument("--embedding-device", help="device of the embedding model (default: SemMVConfig, cuda:0)")
    reuse.add_argument("--execution-judge-model", help="relation judge model id (default llama-3.3-70b)")
    reuse.add_argument("--reuse-judge-model", help="row judge model id (default llama-3.3-70b)")
    reuse.add_argument("--skip-preflight", action="store_true", help="do not check the validation models first")
  
    reuse.add_argument("--reranker-devices", default=DEFAULT_RERANKER_DEVICES,
                       help="devices of the reranker of the algo method, comma-separated, data-parallel "
                            f"(default {DEFAULT_RERANKER_DEVICES})")
    reuse.add_argument("--reranker-cache-dir",
                       help="Hugging Face cache directory that holds the reranker (default: the default cache)")
    reuse.add_argument("--reranker-token-budget", type=int, default=20000)
    reuse.add_argument("--policy", choices=("default", "mintime", "mincost", "maxquality"), default="default",
                       help="optimizer policy; default = palimpzest's default")
    reuse.add_argument("--reset-prefix-cache", action="store_true",
                       help="reset the vLLM prefix cache once before every replay (server idle, HTTP 200 and "
                            "{\"success\": true} are checked; needs VLLM_SERVER_DEV_MODE=1); a failed reset fails the replay")
    reuse.add_argument("--history-setting-exceptions", default="",
                       help="comma-separated settings that may differ from the loaded History statistics "
                            "(e.g. partial_reuse_method)")
    reuse.add_argument("--no-warmup", action="store_true", help="do not load BGE / the reranker before the replays")
    reuse.add_argument("--fake-validation", action="store_true", help=argparse.SUPPRESS)  # runs without a server
    args = parser.parse_args(argv)
    if history_tool:
        args.strategies, args.start, args.stop, args.history_dir = args.strategy, "history", "history", None
        if args.mv_dir is None:
            parser.error("--mv-dir is needed: History starts from the saved pre-History MVs")
    else:
        args.stop = "execution"
        if args.start == "execution" and (args.history_dir is None or args.mv_dir is None):
            parser.error("--start execution needs --mv-dir (Execution-start MVs) and --history-dir (History statistics)")

    if args.summarize:
        print(render(summarize(args.summarize)))
        return 0
    root = find_benchmark_root(args.benchmark_root)
    if root is None:
        parser.error("cannot find suite.json; pass --benchmark-root")
    if not (root / args.traces_dir).is_dir():
        parser.error(f"no trace folder {root / args.traces_dir}")
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    traces = args.traces.split(",") if args.traces else [t["trace_id"] for t in suite["traces"]]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    if set(strategies) - set(STRATEGIES):
        parser.error(f"unknown strategies {sorted(set(strategies) - set(STRATEGIES))}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_run_dir = (args.out / args.llm / args.traces_dir / "replays" if history_tool
                       else HERE / "runs" / f"{args.llm}-{stamp}")
    run_dir = (args.run_dir or default_run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    install_llm(args, root)
    if args.reuse == "validation":
        if args.partial_reuse_method is None:
            args.partial_reuse_method = "baseline" if args.llm == "labels" else "algo"
        if args.fake_validation and args.llm != "labels":
            parser.error("--fake-validation needs --llm labels")
        install_validation_hooks(args)
        if not (args.skip_preflight or args.fake_validation):
            problems = preflight_validation(args)
            if problems:
                raise SystemExit("validation preflight failed:\n  - " + "\n  - ".join(problems)
                                 + "\nfix the setup, pass overrides (see --help), or --skip-preflight")
    model = create_model(args)
    config = QueryProcessorConfig(
        available_models=[model], progress=False, verbose=False, semmv=SemMVConfig(enabled=False),
        max_workers=args.max_workers, reasoning_effort=args.reasoning_effort, **policy_kwargs(args),
    )
    # Install the per-event recording and load the local models before any clock starts.
    profiling.install(sys.modules[__name__], args)
    reranker = configure_reranker(args) if args.reuse == "validation" else None
    warmup = None
    if args.reuse == "validation" and not (args.no_warmup or args.fake_validation):
        warmup = profiling.warmup(args, SemMVConfig(**semmv_overrides(args)))
        print(f"warm-up: {warmup}", flush=True)
    manifest = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "palimpzest": str(Path(palimpzest.__file__).parent), "model": model.value, "runs": {},
                "palimpzest_git": palimpzest_git(), "warmup": warmup, "reuse_algo": reranker, "gpus_at_start": gpu_memory()}
    print(f"palimpzest from {manifest['palimpzest']}\nLLM {args.llm} ({model.value})\n"
          f"data {data_dir(root)}\ntraces {root / args.traces_dir}\nrun dir {run_dir}", flush=True)
    manifest["data_dir"] = str(data_dir(root))
    manifest["prices"] = PRICES
    print(f"prices ({PRICES['source']}): ${PRICES['usd_per_input_token'] * 1e6:.2f} / "
          f"${PRICES['usd_per_output_token'] * 1e6:.2f} per 1M input / output tokens", flush=True)

    for trace in traces:
        benchmark = load_trace(root, trace, args.traces_dir)
        for strategy in strategies:
            out = run_dir / trace / f"{strategy}.json"
            saved_history = history_file(args.out, args.llm, args.traces_dir, trace) if history_tool else None
            if (args.skip_existing and out.is_file()) or (
                    history_tool and saved_history.is_file() and not args.force):
                print(f"\n== {trace}: {saved_history if history_tool else out} exists, skipped", flush=True)
                continue
            print(f"\n== {trace} {strategy}" + (" (History only)" if history_tool else
                                                 " (Execution only)" if args.start == "execution" else ""),
                  flush=True)
            try:
                history = load_history(args, trace) if args.start == "execution" else None
                args.node_root = run_dir / trace / strategy  # the event folders of this replay
                if args.node_root.exists():
                    import shutil

                    shutil.rmtree(args.node_root)  # a re-run of this (trace, strategy) starts clean
                cache_reset = (profiling.reset_prefix_cache(args.base_url)
                               if getattr(args, "reset_prefix_cache", False) and args.llm == "vllm" else None)
                if cache_reset:
                    print(f"   prefix cache reset: {cache_reset}", flush=True)
                machine_before = {"load_average": list(os.getloadavg()), "gpus": gpu_memory()}
                with tempfile.TemporaryDirectory(prefix=f"trace-{trace}-{strategy}-", dir=state_root(run_dir)) as tmp:
                    result = replay(args, benchmark, strategy, config, Path(tmp), history)
                result["prefix_cache_reset"] = cache_reset
                # Requests the server finished but the runner did not record come from other clients or retries.
                if args.llm == "vllm":
                    try:
                        after = profiling.server_metrics(args.base_url)
                        result["server_after"] = after
                        if cache_reset:
                            before = cache_reset["server_before"]
                            recorded = result["profile"]["llm_calls_recorded"]
                            result["server_requests"] = {
                                "finished_by_server": after["finished"] - before["finished"],
                                "recorded_by_runner": recorded,
                                "not_recorded": after["finished"] - before["finished"] - recorded,
                                "prefix_cache_queries": after["prefix_cache_queries"] - before["prefix_cache_queries"],
                                "prefix_cache_hits": after["prefix_cache_hits"] - before["prefix_cache_hits"]}
                    except Exception as exc:  # noqa: BLE001 - diagnostics only
                        result["server_after"] = f"unavailable: {type(exc).__name__}: {exc}"
                result["machine_before"] = machine_before
                result["machine_after"] = {"load_average": list(os.getloadavg()), "gpus": gpu_memory()}
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
                if history_tool:
                    save_history(args, benchmark, strategy, result, saved_history)
                    print(f"   History statistics -> {saved_history}", flush=True)
                row = summary_row(result)
                manifest["runs"][f"{trace}/{strategy}"] = {"status": "ok", "wall_secs": result["wall_secs"],
                                                           "prefix_cache_reset": cache_reset,
                                                           "server_requests": result.get("server_requests"),
                                                           "machine_after": result["machine_after"]}
                print(f"   {row['queries']} queries, {row['reused']} reused, {row['maint']} maintenances, "
                      f"{row['llm_rows']} rows, wasted {row['wasted']}, wait {row['wait_s']:.1f}s, "
                      f"LLM errors {row['llm_err']}, {result['wall_secs']:.0f}s", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep the other runs going
                import traceback

                manifest["runs"][f"{trace}/{strategy}"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                                           "traceback": traceback.format_exc()[-4000:]}
                print(f"   FAILED: {type(exc).__name__}: {exc}", flush=True)
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    rows = summarize(run_dir)
    print("\n" + render(rows))
    print(f"\nresults: {run_dir}  (summary.csv, <trace>/<strategy>.json)")
    return 0 if all(r["status"] == "ok" for r in manifest["runs"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
