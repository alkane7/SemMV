"""Per-event recording of a trace replay: stage timings, LLM calls, executed plans and results.

``install`` wraps the LLM calls, validation, planning, plan execution, the reuse operators and the maintenance
batches with timers; the wrappers change no decision. ``RunRecorder`` writes one folder per trace event (node):

  <run>/<trace>/<strategy>/nodes/<NNN>_<event id>_<type>/
      node.json          identity and timing: planned arrival, start, finish, queue, service, latency
      event.json         the trace event
      metrics.json       the runner's record of the node: reuse, cost, LLM calls, wait for maintenance
      profile.json       time of every stage, LLM-call latencies, per-operator statistics, validation detail
      llm_calls.jsonl    one line per LLM call made for the node
      plan.txt           the executed physical plans                                      (queries only)
      result.json        returned row keys and their comparison with the trace reference  (queries only)
      rows.jsonl         one line per operator and input row: outcome, time, tokens       (queries only)
      maintenance.json   maintenance batches, executions and decisions between the start of this node and the
                         start of the next one

and per (trace, strategy): ``nodes.csv`` (one row per node), ``maintenance_batches.json``,
``maintenance_llm_calls.jsonl`` (the LLM calls of maintenance) and ``activity.json`` (busy and idle time).

Times are in seconds: ``*_offset_secs`` from the start of the node, ``*_stage_secs`` from the start of its stage.
"""

from __future__ import annotations

import contextvars
import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

TAG: contextvars.ContextVar = contextvars.ContextVar("e2e_tag", default=None)  # {"role", "node" | "batch"}
LOCK = threading.Lock()
STATE = {"installed": False, "run": None, "recorder": None, "batch_seq": 0}


def now() -> float:
    return time.perf_counter()


# The pipeline stamps maintenance with time.monotonic(); nodes use time.perf_counter().
CLOCK_SHIFT = time.perf_counter() - time.monotonic()


def dump(path: Path, document) -> None:
    path.write_text(json.dumps(document, indent=1, default=str, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_lines(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")


def _usage(response) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    return (int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0))


def _finish_reason(response) -> str | None:
    try:
        return response.choices[0].finish_reason
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def _log_call(kind: str, started: float, ended: float, response, error: str | None) -> None:
    recorder = STATE["recorder"]
    if recorder is None:
        return
    tag = TAG.get() or {}
    tokens_in, tokens_out = (0, 0) if response is None else _usage(response)
    recorder.add_call({
        "kind": kind, "role": tag.get("role"), "node": tag.get("node"), "batch": tag.get("batch"),
        "start": started, "end": ended, "latency_secs": ended - started,
        "input_tokens": tokens_in, "output_tokens": tokens_out,
        "finish_reason": None if response is None else _finish_reason(response),
        "error": error, "thread": threading.current_thread().name,
    })


def _span(name: str, started: float, ended: float, **extra) -> None:
    """Record a timed stage for the query node the calling thread works for."""
    recorder = STATE["recorder"]
    tag = TAG.get() or {}
    if recorder is not None and tag.get("role") == "query":
        recorder.add_span(tag.get("node"), {"stage": name, "start": started, "end": ended,
                                            "secs": ended - started, **extra})


def install(run_module, args) -> None:
    """Wrap the timed functions of Palimpzest and SemMV with recorders, once per process."""
    if STATE["installed"]:
        return
    STATE["installed"], STATE["run"] = True, run_module

    # --- worker threads inherit the submitter's context, so their LLM calls are attributed to its node or batch
    submit = ThreadPoolExecutor.submit

    def submit_with_context(self, fn, /, *call_args, **kwargs):
        return submit(self, contextvars.copy_context().run, fn, *call_args, **kwargs)

    ThreadPoolExecutor.submit = submit_with_context

    # --- filter and row-judge calls; the latency includes the runner's retries
    import litellm

    inner = litellm.completion

    def completion(*call_args, **kwargs):
        kind = "row_judge" if getattr(run_module._ROW_JUDGE, "active", False) else "filter"
        started = now()
        try:
            response = inner(*call_args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - logged, then raised unchanged
            _log_call(kind, started, now(), None, f"{type(exc).__name__}: {exc}"[:300])
            raise
        _log_call(kind, started, now(), response, None)
        return response

    completion._trace_original = getattr(inner, "_trace_original", inner)
    litellm.completion = completion

    # --- validation
    from palimpzest.semmv.reuse import pipeline as reuse_pipeline
    from palimpzest.semmv.reuse.validation.relation import RelationJudge

    create = RelationJudge._create_completion

    def judge_completion(self, **kwargs):
        started = now()
        try:
            response = create(self, **kwargs)
        except Exception as exc:  # noqa: BLE001
            _log_call("validation", started, now(), None, f"{type(exc).__name__}: {exc}"[:300])
            raise
        _log_call("validation", started, now(), response, None)
        return response

    RelationJudge._create_completion = judge_completion

    analyze = reuse_pipeline.ReusePipeline.analyze

    def timed_analyze(self, expression, current_source, views, groups=None):
        detail: dict = {"views_offered": len(views), "steps": {}}
        restore = []

        def wrap(owner_name: str, method_name: str, step: str, summarize):
            owner = getattr(self, owner_name, None)
            method = getattr(owner, method_name, None)
            if owner is None or method is None:
                return

            def timed(*a, **k):
                t = now()
                out = method(*a, **k)
                entry = detail["steps"].setdefault(step, {"secs": 0.0, "calls": 0})
                entry["secs"] += now() - t
                entry["calls"] += 1
                try:
                    entry.update(summarize(out))
                except Exception as exc:  # noqa: BLE001 - diagnostics only
                    entry["summary_error"] = f"{type(exc).__name__}: {exc}"[:200]
                return out

            try:
                setattr(owner, method_name, timed)
                restore.append((owner, method_name))
            except Exception:  # noqa: BLE001 - the step is then only part of the total
                pass

        def view_name(view) -> str:
            return str(getattr(getattr(view, "metadata", view), "view_name", view))

        wrap("matcher", "match", "structural_match",
             lambda out: {"matched": [view_name(m.view) for m in out]})
        wrap("embedding_selector", "select", "embedding_filter",
             lambda out: {"kept": [view_name(v) for v in out]})
        # Similarity of every structurally matched view, kept or not.
        selector = getattr(self, "embedding_selector", None)
        evaluate = getattr(selector, "evaluate", None)
        if evaluate is not None:
            def scored(*a, **k):
                out = evaluate(*a, **k)
                try:
                    detail["embedding_threshold"] = selector.embedding_threshold
                    detail.setdefault("embedding_scores", []).extend(
                        {"view": view_name(c.view), "similarity": c.similarity,
                         "kept": c.similarity >= selector.embedding_threshold} for c in out)
                except Exception as exc:  # noqa: BLE001 - diagnostics only
                    detail["embedding_scores_error"] = f"{type(exc).__name__}: {exc}"[:200]
                return out

            try:
                setattr(selector, "evaluate", scored)
                restore.append((selector, "evaluate"))
            except Exception:  # noqa: BLE001
                pass
        wrap("relation_judge", "judge_many", "relation_judge",
             lambda out: {"results": [{"view": view_name(r.match.view), "relation": r.match.relation.value,
                                       "claimed": r.claimed.value, "reason": str(r.reason)[:500], "output": r.output,
                                       "error": r.error, "witness": r.witness} for r in out]})
        wrap("planner", "plan", "reuse_planning",
             lambda out: {"options": len(out)})
        started = now()
        try:
            options = analyze(self, expression, current_source, views, groups)
        finally:
            for owner, method_name in restore:
                try:
                    delattr(owner, method_name)
                except Exception:  # noqa: BLE001
                    pass
        detail["predicate"] = str(expression.operator.filter.filter_condition)
        detail["options"] = [{"view": view_name(o.view), "relation": o.relation.value,
                              "strategy": o.strategy.value} for o in options]
        _span("validation", started, now(), detail=detail)
        return options

    reuse_pipeline.ReusePipeline.analyze = timed_analyze

    # --- planning
    from palimpzest.query.optimizer.optimizer import Optimizer

    optimize = Optimizer.optimize

    def timed_optimize(self, dataset, *a, **k):
        started = now()
        plans = optimize(self, dataset, *a, **k)
        _span("optimize", started, now(),
              excluded_views=len(getattr(self, "semmv_excluded_view_ids", ()) or ()))
        return plans

    Optimizer.optimize = timed_optimize

    # --- waiting for maintenance before reading the selected views
    from palimpzest.semmv.mv.view_access import ViewAccessCoordinator

    access = ViewAccessCoordinator.query_access

    @contextmanager
    def timed_access(self, view_ids):
        started = now()
        with access(self, view_ids):
            _span("view_access_wait", started, now(), views=len(view_ids))
            yield

    ViewAccessCoordinator.query_access = timed_access

    # --- plan execution
    from palimpzest.query.execution import execution_strategy as strategies_module
    from palimpzest.query.execution import parallel_execution_strategy as parallel_module

    seen = set()
    for module in (strategies_module, parallel_module):
        for cls in vars(module).values():
            if isinstance(cls, type) and "execute_plan" in vars(cls) and cls not in seen:
                seen.add(cls)

                def make(execute):
                    def timed_execute(self, plan, *a, **k):
                        started = now()
                        out = execute(self, plan, *a, **k)
                        _span("execute_plan", started, now(), operators=[type(op).__name__ for op in plan])
                        return out
                    return timed_execute

                cls.execute_plan = make(cls.execute_plan)

    # --- reuse operators and reranker scorers
    from palimpzest.semmv.operators import _phyannotatedreuse as annotated
    from palimpzest.semmv.reuse import algo as algo_module

    def numbers(mapping) -> dict:
        return {k: v for k, v in (mapping or {}).items() if isinstance(v, (int, float, str, bool, list, type(None)))}

    for cls in (annotated._PhysicalAnnotatedReuse, annotated._PhysicalAnnotatedReuseAlgo):
        if "__call__" not in vars(cls):
            continue

        def make_call(call, cls=cls):
            def timed_call(self, candidates):
                started = now()
                out = call(self, candidates)
                try:
                    inputs = len(candidates)
                except TypeError:
                    inputs = 1
                _span("reuse_operator", started, now(), operator=type(self).__name__,
                      relation=str(getattr(self, "relation_name", None)), view_id=str(getattr(self, "view_id", None)),
                      method=str(getattr(self, "method", None)), inputs=inputs,
                      run=numbers(getattr(self, "last_run", None)))
                return out
            return timed_call

        cls.__call__ = make_call(cls.__call__)

    for name in ("DataParallelReranker", "LocalQwen3RerankScorer"):
        cls = getattr(algo_module, name, None)
        if cls is None or "__call__" not in vars(cls):
            continue

        def make_score(call, name=name):
            def timed_score(self, texts, query, *a, **k):
                started = now()
                out = call(self, texts, query, *a, **k)
                if name == "DataParallelReranker":  # the per-device scorers run inside it
                    _span("rerank_scoring", started, now(), rows=len(texts))
                return out
            return timed_score

        cls.__call__ = make_score(cls.__call__)

    # --- maintenance batches
    from palimpzest.semmv.mv.maintenance_worker import MaintenanceWorker

    execute_batch = MaintenanceWorker._execute_batch

    def timed_batch(self, source_work, **kwargs):
        with LOCK:
            STATE["batch_seq"] += 1
            batch_id = STATE["batch_seq"]
        recorder = STATE["recorder"]
        entry = {"batch": batch_id, "start": now(), "views": sorted(kwargs.get("target_view_ids", ())),
                 "force_refresh": kwargs.get("force_refresh"), "decided": kwargs.get("decided"),
                 "query_caused": kwargs.get("query_caused"),
                 "node_at_start": None if recorder is None else recorder.current_node_id()}
        token = TAG.set({"role": "maintenance", "batch": batch_id})
        try:
            return execute_batch(self, source_work, **kwargs)
        except Exception as exc:  # noqa: BLE001 - recorded, then raised unchanged
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            TAG.reset(token)
            entry["end"] = now()
            entry["secs"] = entry["end"] - entry["start"]
            if recorder is not None:
                recorder.add_batch(entry)

    MaintenanceWorker._execute_batch = timed_batch


def server_metrics(base_url: str) -> dict:
    """Return the running, waiting and finished request counts and the prefix-cache counters of the vLLM server."""
    import urllib.request

    out = {"running": 0.0, "waiting": 0.0, "finished": 0.0, "prefix_cache_queries": 0.0, "prefix_cache_hits": 0.0}
    names = {"vllm:num_requests_running{": "running", "vllm:num_requests_waiting{": "waiting",
             "vllm:prefix_cache_queries_total{": "prefix_cache_queries", "vllm:prefix_cache_hits_total{": "prefix_cache_hits"}
    with urllib.request.urlopen(base_url.rsplit("/v1", 1)[0] + "/metrics", timeout=10) as response:
        for line in response.read().decode("utf-8").splitlines():
            if line.startswith("vllm:request_success_total{"):
                out["finished"] += float(line.rsplit(" ", 1)[-1])
            for prefix, key in names.items():
                if line.startswith(prefix):
                    out[key] = float(line.rsplit(" ", 1)[-1])
    return out


def reset_prefix_cache(base_url: str, idle_wait_secs: int = 60, attempts: int = 10) -> dict:
    """Reset the prefix cache of an idle vLLM server (started with VLLM_SERVER_DEV_MODE=1) and confirm it.

    Raises RuntimeError when the server stays busy or does not answer {"success": true}.
    """
    import urllib.error
    import urllib.request

    def idle() -> dict:
        for _ in range(idle_wait_secs):
            metrics = server_metrics(base_url)
            if metrics["running"] == 0 and metrics["waiting"] == 0:
                return metrics
            time.sleep(1)
        raise RuntimeError(f"vLLM server is busy with other requests, the prefix cache was not reset: {metrics}")

    before, last = idle(), None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(base_url.rsplit("/v1", 1)[0] + "/reset_prefix_cache", data=b"", method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"prefix-cache reset failed with HTTP {error.code} "
                               "(is the server started with VLLM_SERVER_DEV_MODE=1?)") from error
        try:
            last = json.loads(body)
        except ValueError:
            last = body
        if isinstance(last, dict) and last.get("success") is True:
            return {"success": True, "attempts": attempt, "server_before": before,
                    "at_utc": datetime.now(timezone.utc).isoformat()}
        time.sleep(1)
        idle()
    raise RuntimeError(f"prefix-cache reset did not succeed after {attempts} attempts (last answer: {last!r})")


def warmup(args, semmv_config) -> dict:
    """Load the embedding model and, for the "algo" method, the reranker; returns the load times in seconds."""
    from palimpzest.semmv.reuse import pipeline as reuse_pipeline

    timings = {}
    started = now()
    embedding = reuse_pipeline.LocalSentenceEmbedding(str(semmv_config.embedding_model), semmv_config.embedding_device)
    embedding(input=["warm-up predicate"])
    timings["embedding_secs"] = now() - started
    algo = semmv_config.reuse_algo
    if semmv_config.partial_reuse_method == "algo" and algo is not None:
        started = now()
        algo.scorer(["warm-up row one", "warm-up row two"] * 32, "warm-up predicate")
        timings["reranker_secs"] = now() - started
    return timings


class RunRecorder:
    """Collect the calls, stages and maintenance batches of one (trace, strategy) replay and write its files."""

    def __init__(self, args, benchmark, strategy: str, root: Path, names: dict, prices: dict) -> None:
        self.args, self.benchmark, self.strategy, self.names, self.prices = args, benchmark, strategy, names, prices
        self.root = Path(root)
        self.nodes_dir = self.root / "nodes"
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.nodes: list[dict] = []
        self.calls: list[dict] = []
        self.spans: dict[int, list[dict]] = {}
        self.batches: list[dict] = []
        self._current: dict | None = None
        self._token = None
        STATE["recorder"] = self

    # ---- collection (called from any thread)
    def add_call(self, call: dict) -> None:
        with self.lock:
            if call["role"] is None and self._current is not None and call["kind"] in ("row_judge", "validation"):
                call["role"], call["node"] = "query", self._current["index"]  # only queries run these
                call["attributed"] = "current_node"
            self.calls.append(call)

    def add_span(self, node_index, span: dict) -> None:
        with self.lock:
            self.spans.setdefault(node_index, []).append(span)

    def add_batch(self, entry: dict) -> None:
        with self.lock:
            self.batches.append(entry)

    def current_node_id(self):
        current = self._current
        return None if current is None else current["index"]

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return (input_tokens * self.prices["usd_per_input_token"]
                + output_tokens * self.prices["usd_per_output_token"])

    # ---- node life cycle (replay thread)
    def begin(self, index: int, stage: str, event: dict, timing: dict, origin: float) -> dict:
        name = f"{index + 1:03d}_{event.get('event_id', 'E')}_{event['event_type']}"
        # Runs inside the node's service time: nothing is written here, and the time spent is "recording_secs".
        entered = now()
        node = {"index": index, "name": name, "dir": self.nodes_dir / name, "stage": stage, "event": event,
                "origin": origin, "start": origin + timing["start_secs"], "timing": timing, "recording_secs": 0.0}
        with self.lock:
            self.nodes.append(node)
            self._current = node
        self._token = TAG.set({"role": "query" if event["event_type"] == "query" else "mutation", "node": index})
        node["recording_secs"] += now() - entered
        return node

    def _close(self, node: dict) -> None:
        node["end"] = now()
        if self._token is not None:
            TAG.reset(self._token)
            self._token = None

    def node_calls(self, node: dict) -> list[dict]:
        with self.lock:
            return [c for c in self.calls if c.get("role") == "query" and c.get("node") == node["index"]]

    def query_llm_cost(self, node: dict) -> dict:
        """Return calls, tokens and cost of the query's filter, row-judge and validation calls, per kind."""
        totals = {kind: {"calls": 0, "input_tokens": 0, "output_tokens": 0} for kind in ("filter", "row_judge", "validation")}
        for call in self.node_calls(node):
            entry = totals[call["kind"]]
            entry["calls"] += 1
            entry["input_tokens"] += call["input_tokens"]
            entry["output_tokens"] += call["output_tokens"]
        for entry in totals.values():
            entry["cost_usd"] = self.cost(entry["input_tokens"], entry["output_tokens"])
        return totals

    def end_mutation(self, node: dict, changed: int) -> None:
        self._close(node)
        node["metrics"] = {"changed_rows": changed, "table_key": node["event"].get("table_key")}
        node["profile"] = {"apply_secs": node["timing"].get("service_secs")}

    def hold_result(self, node: dict, result, primary_key: str) -> None:
        """Keep the result object of a query; ``finish`` reads it after the replay, outside the timed part."""
        node["held_result"] = (result, primary_key)

    def _read_result(self, node: dict) -> None:
        """Extract the returned keys, the plans and the operator and row statistics from the held result."""
        result, primary_key = node.pop("held_result")
        node["result_keys"] = sorted(str(r.to_dict()[primary_key]) for r in result)
        stats = result.execution_stats
        operators, rows, plans = [], [], []
        if stats is not None:
            node["stats"] = {"optimization_secs": stats.optimization_time,
                             "plan_execution_secs": stats.plan_execution_time,
                             "total_execution_secs": getattr(stats, "total_execution_time", None),
                             "total_execution_cost_usd": stats.total_execution_cost,
                             "total_optimization_cost_usd": getattr(stats, "total_optimization_cost", None)}
            for plan_id, plan_stats in stats.plan_stats.items():
                plans.append({"plan_id": plan_id, "plan": plan_stats.plan_str,
                              "plan_secs": getattr(plan_stats, "total_plan_time", None),
                              "plan_cost_usd": getattr(plan_stats, "total_plan_cost", None)})
                for position, (op_id, op) in enumerate(plan_stats.operator_stats.items()):
                    records = op.record_op_stats_lst
                    how: dict[str, int] = {}
                    for r in records:
                        answer = r.answer if isinstance(r.answer, dict) else {}
                        how[str(answer.get("reuse", "n/a"))] = how.get(str(answer.get("reuse", "n/a")), 0) + 1
                        rows.append({
                            "plan_id": plan_id, "operator_position": position, "operator": op.op_name,
                            "key": None if not isinstance(r.record_state, dict) else r.record_state.get(primary_key),
                            "passed": r.passed_operator, "decided_by": answer.get("reuse"), "rank": answer.get("rank"),
                            "time_secs": r.time_per_record, "cost_usd": r.cost_per_record,
                            "llm_calls": getattr(r, "total_llm_calls", None),
                            "llm_call_secs": getattr(r, "llm_call_duration_secs", None),
                            "input_tokens": getattr(r, "input_text_tokens", None),
                            "output_tokens": getattr(r, "output_text_tokens", None),
                            "model": r.model_name,
                        })
                    operators.append({
                        "plan_id": plan_id, "position": position, "operator": op.op_name, "full_op_id": op_id,
                        "records_in": len(records), "records_passed": sum(bool(r.passed_operator) for r in records),
                        "decided_by": how,
                        "llm_calls": int(sum(getattr(r, "total_llm_calls", 0) or 0 for r in records)),
                        "sum_time_per_record_secs": sum(r.time_per_record or 0.0 for r in records),
                        "sum_cost_usd": sum(r.cost_per_record or 0.0 for r in records),
                        "operator_wall_secs": getattr(op, "total_op_time", None),
                        "operator_cost_usd": getattr(op, "total_op_cost", None),
                    })
        node["operators"], node["rows"], node["plans"] = operators, rows, plans

    def end_query(self, node: dict, record: dict, reference: dict) -> None:
        """Close a query node and attach the runner's record and the trace reference."""
        self._close(node)
        record["recording_secs"] = node["recording_secs"]
        node["metrics"] = record
        node["reference"] = reference

    # ---- writing
    def _profile(self, node: dict) -> dict:
        start = node["start"]
        with self.lock:
            spans = sorted(self.spans.get(node["index"], []), key=lambda s: s["start"])
        stages = []
        totals: dict[str, float] = {}
        for span in spans:
            entry = {k: v for k, v in span.items() if k not in ("start", "end")}
            entry["start_offset_secs"], entry["end_offset_secs"] = span["start"] - start, span["end"] - start
            stages.append(entry)
            totals[span["stage"]] = totals.get(span["stage"], 0.0) + span["secs"]
        calls = self.node_calls(node)
        by_kind = {}
        for kind in ("validation", "filter", "row_judge"):
            mine = sorted(c["latency_secs"] for c in calls if c["kind"] == kind)
            if not mine:
                continue
            window = (min(c["start"] for c in calls if c["kind"] == kind), max(c["end"] for c in calls if c["kind"] == kind))
            by_kind[kind] = {
                "calls": len(mine), "sum_latency_secs": sum(mine), "mean_latency_secs": sum(mine) / len(mine),
                "p50_latency_secs": mine[len(mine) // 2], "p95_latency_secs": mine[min(len(mine) - 1, int(0.95 * len(mine)))],
                "max_latency_secs": mine[-1], "first_start_offset_secs": window[0] - start,
                "last_end_offset_secs": window[1] - start, "wall_window_secs": window[1] - window[0],
                "errors": sum(c["error"] is not None for c in calls if c["kind"] == kind),
            }
        timing, stats = node["timing"], node.get("stats", {})
        service = timing.get("service_secs")
        # Stages nest: optimize contains validation; execute_plan contains the reuse operator and its scoring.
        summary = {
            "queue_secs": timing.get("queue_secs"), "service_secs": service, "latency_secs": timing.get("latency_secs"),
            "optimize_secs": totals.get("optimize"), "validation_secs": totals.get("validation"),
            "planning_without_validation_secs": (None if "optimize" not in totals
                                                 else totals["optimize"] - totals.get("validation", 0.0)),
            "view_access_wait_secs": totals.get("view_access_wait"),
            "execute_plan_secs": totals.get("execute_plan"),
            "reuse_operator_secs": totals.get("reuse_operator"),
            "rerank_scoring_secs": totals.get("rerank_scoring"),
            "other_secs": (None if service is None else service - totals.get("optimize", 0.0)
                           - totals.get("view_access_wait", 0.0) - totals.get("execute_plan", 0.0)),
            "palimpzest_optimization_secs": stats.get("optimization_secs"),
            "palimpzest_plan_execution_secs": stats.get("plan_execution_secs"),
        }
        validation = [s["detail"] for s in spans if s["stage"] == "validation"]
        for detail in validation:
            for step, entry in detail.get("steps", {}).items():
                summary[f"validation_{step}_secs"] = summary.get(f"validation_{step}_secs", 0.0) + entry["secs"]
        return {"summary": summary, "llm_calls": by_kind, "stages": stages, "validation": validation,
                "reuse_operators": [{k: v for k, v in s.items() if k not in ("start", "end", "stage")}
                                    for s in spans if s["stage"] == "reuse_operator"],
                "operators": node.get("operators", []), "palimpzest_stats": stats}

    def _write_node(self, node: dict, next_start: float | None, maintenance_events: list, decisions: list,
                    experiment_origin: float | None) -> dict:
        directory, event, timing = node["dir"], node["event"], node["timing"]
        directory.mkdir(parents=True, exist_ok=True)
        dump(directory / "event.json", event)
        start = node["start"]
        is_query = event["event_type"] == "query"
        calls = self.node_calls(node)
        identity = {
            "trace_id": self.benchmark.trace_id, "strategy": self.strategy, "node": node["name"],
            "index": node["index"], "stage": node["stage"], "event_id": event.get("event_id"),
            "event_type": event["event_type"], "sequence": event.get("sequence"),
            "table_key": event.get("table_key"),
            "template_id": (event.get("query_plan", {}).get("node_bindings", {}).get("semantic_filter", {})
                            .get("template_id") if is_query else None),
            "scheduled_offset_ms": event.get("scheduled_offset_ms"),
            "arrival_secs": timing.get("arrival_secs"), "start_secs": timing.get("start_secs"),
            "finish_secs": timing.get("finish_secs"), "queue_secs": timing.get("queue_secs"),
            "service_secs": timing.get("service_secs"), "latency_secs": timing.get("latency_secs"),
            "recording_secs": node.get("recording_secs"),
            "bookkeeping_after_finish_secs": timing.get("bookkeeping_after_finish_secs"),
        }
        dump(directory / "node.json", identity)
        metrics = dict(node.get("metrics", {}))
        dump(directory / "metrics.json", metrics)
        profile = self._profile(node) if is_query else {"summary": {
            "queue_secs": timing.get("queue_secs"), "service_secs": timing.get("service_secs"),
            "latency_secs": timing.get("latency_secs")}}
        dump(directory / "profile.json", profile)
        dump_lines(directory / "llm_calls.jsonl", (
            {"kind": c["kind"], "start_offset_secs": c["start"] - start, "end_offset_secs": c["end"] - start,
             "latency_secs": c["latency_secs"], "input_tokens": c["input_tokens"], "output_tokens": c["output_tokens"],
             "cost_usd": self.cost(c["input_tokens"], c["output_tokens"]), "finish_reason": c["finish_reason"],
             "error": c["error"], "thread": c["thread"]} for c in sorted(calls, key=lambda c: c["start"])))
        if is_query:
            (directory / "plan.txt").write_text(
                "\n\n".join(f"# plan {p['plan_id']}\n{p['plan']}" for p in node.get("plans", [])) + "\n", encoding="utf-8")
            reference = node.get("reference") or {}
            positive = {str(v) for v in reference.get("positive_row_ids", ())}
            excluded = {str(v) for name in ("uncertain_row_ids", "unknown_row_ids", "unlabeled_reference_row_ids")
                        for v in reference.get(name, ())}
            keys = set(node.get("result_keys", ()))
            dump(directory / "result.json", {
                "result_rows": len(keys), "result_keys": sorted(keys),
                "reference": {"query_instance_id": reference.get("query_instance_id"),
                              "active_row_count": reference.get("active_row_count"),
                              "positive_rows": len(positive), "excluded_rows": len(excluded)},
                "check": metrics.get("reference"),
                "false_positive_keys": sorted(keys - positive - excluded),
                "false_negative_keys": sorted((positive - excluded) - keys),
            })
            dump_lines(directory / "rows.jsonl", node.get("rows", []))
        # Maintenance in [this node's start, next node's start).
        end = float("inf") if next_start is None else next_start
        with self.lock:
            batches = [b for b in self.batches if start <= b["start"] < end]
            maintenance_calls = {b["batch"]: [c for c in self.calls if c.get("batch") == b["batch"]] for b in batches}
        batch_docs = []
        for b in batches:
            mine = maintenance_calls[b["batch"]]
            batch_docs.append({
                "batch": b["batch"], "views": [self.names.get(v, v) for v in b["views"]],
                "query_caused": b["query_caused"], "decided": b["decided"], "force_refresh": b["force_refresh"],
                "start_offset_secs": b["start"] - start, "secs": b["secs"], "error": b.get("error"),
                "llm_calls": len(mine), "llm_input_tokens": sum(c["input_tokens"] for c in mine),
                "llm_output_tokens": sum(c["output_tokens"] for c in mine),
                "llm_cost_usd": self.cost(sum(c["input_tokens"] for c in mine), sum(c["output_tokens"] for c in mine)),
                "llm_sum_latency_secs": sum(c["latency_secs"] for c in mine),
            })

        def in_window(seconds) -> bool:
            if experiment_origin is None or seconds is None:
                return False
            return start <= experiment_origin + seconds + CLOCK_SHIFT < end

        def named(item: dict) -> dict:
            return {**item, "view": self.names.get(item.get("view_id"), item.get("view_name"))}

        time_keys = ("t_started", "t")  # time stamps of maintenance executions and decisions

        def stamp(item: dict):
            return next((item[k] for k in time_keys if item.get(k) is not None), None)

        dump(directory / "maintenance.json", {
            "window": "from this node's start to the next node's start",
            "batches": batch_docs,
            "executions": [named(e) for e in maintenance_events if in_window(stamp(e))],
            "decisions": [named(d) for d in decisions if in_window(stamp(d))],
        })
        summary = profile["summary"]
        llm = profile.get("llm_calls", {})
        row = {**identity,
               **{f"{kind}_calls": llm.get(kind, {}).get("calls", 0) for kind in ("validation", "filter", "row_judge")},
               **{f"{kind}_sum_latency_secs": llm.get(kind, {}).get("sum_latency_secs", 0.0)
                  for kind in ("validation", "filter", "row_judge")},
               **{k: v for k, v in summary.items() if k not in identity},
               "reused_mv": metrics.get("reused_mv"), "reuse_relations": ",".join(metrics.get("reuse_relations", ()) or ()),
               "execution_cost_usd": metrics.get("execution_cost_usd"),
               "validation_cost_usd": metrics.get("validation_cost_usd"),
               "wait_secs": metrics.get("wait_secs"), "caused_maintenance": metrics.get("caused_maintenance"),
               "result_rows": len(node.get("result_keys", ())) if is_query else None,
               "changed_rows": metrics.get("changed_rows"),
               "maintenance_batches": len(batch_docs),
               "maintenance_llm_calls": sum(b["llm_calls"] for b in batch_docs),
               "maintenance_secs": sum(b["secs"] for b in batch_docs)}
        check = metrics.get("reference") or {}
        for key in ("true_positive", "false_positive", "false_negative", "reference_positive"):
            row[key] = check.get(key)
        return row

    def finish(self, maintenance_events: list, decisions: list, experiment_origin: float | None) -> dict:
        """Write every node folder and the per-replay files; returns a summary for the result JSON."""
        STATE["recorder"] = None
        rows = []
        for position, node in enumerate(self.nodes):
            if "held_result" in node:
                self._read_result(node)
            following = self.nodes[position + 1]["start"] if position + 1 < len(self.nodes) else None
            rows.append(self._write_node(node, following, maintenance_events, decisions, experiment_origin))
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with (self.root / "nodes.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        origin = self.nodes[0]["origin"] if self.nodes else 0.0
        dump(self.root / "maintenance_batches.json", [
            {**{k: v for k, v in b.items() if k not in ("start", "end")}, "views": [self.names.get(v, v) for v in b["views"]],
             "start_stage_secs": b["start"] - origin, "end_stage_secs": b["end"] - origin} for b in self.batches])
        maintenance_calls = [c for c in self.calls if c.get("role") == "maintenance"]
        dump_lines(self.root / "maintenance_llm_calls.jsonl", (
            {"batch": c["batch"], "kind": c["kind"], "start_stage_secs": c["start"] - origin,
             "latency_secs": c["latency_secs"], "input_tokens": c["input_tokens"], "output_tokens": c["output_tokens"],
             "finish_reason": c["finish_reason"], "error": c["error"]} for c in maintenance_calls))
        untagged = [c for c in self.calls if c.get("role") is None]
        # Busy and idle time, computed from the two files written above.
        from activity import activity

        busy_idle = activity(self.root) if rows else {}
        dump(self.root / "activity.json", busy_idle)
        return {"dir": str(self.root), "nodes": len(self.nodes), "llm_calls_recorded": len(self.calls),
                "maintenance_batches": len(self.batches), "maintenance_llm_calls": len(maintenance_calls),
                "untagged_llm_calls": len(untagged),
                "activity": {k: v for k, v in busy_idle.items() if k != "idle_intervals_secs"}}
