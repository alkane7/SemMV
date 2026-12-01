"""Physical subset, superset and exclusive reuse: the view decides part of the rows and the LLM judges the rest.

The view stores a Boolean decision for its predicate V on every source row:

- SUBSET (Q implies V): V=False rows are rejected; V=True rows are undecided.
- SUPERSET (V implies Q): V=True rows pass; V=False rows are undecided.
- EXCLUSIVE (Q and V disjoint): V=True rows are rejected; V=False rows are undecided.

``_PhysicalAnnotatedReuse`` (method ``"baseline"``) judges every undecided row. ``_PhysicalAnnotatedReuseAlgo``
(method ``"algo"``) runs the two-sided scan algorithm on them (reuse/two_sided.py). Both judge a row with the request
of Palimpzest's ``LLMFilter`` under ``PromptStrategy.FILTER_NO_REASONING``.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from pandas.api.types import is_scalar

from palimpzest.constants import Model, PromptStrategy
from palimpzest.core.elements.records import DataRecordSet
from palimpzest.core.models import GenerationStats
from palimpzest.query.operators.aggregate import AggregateOp
from palimpzest.query.operators.filter import FilterOp, LLMFilter
from palimpzest.semmv.cost.costmodel import (
    ALGO_REUSE_METHOD,
    BASELINE_REUSE_METHOD,
    annotated_reuse_estimates,
    reuse_llm_share,
    reuse_score_share,
    undecided_share,
)
from palimpzest.semmv.mv.vllm_model import MODEL_SPECS as VLLM_MODEL_SPECS
from palimpzest.semmv.reuse.algo import ReuseAlgoConfig
from palimpzest.semmv.reuse.two_sided import two_sided_pipelined

logger = logging.getLogger(__name__)

def vllm_judge_model(name: str, base_url: str, max_tokens: int = 1024) -> Model:
    """Return the row judge: served model ``name`` on the OpenAI-compatible ``base_url``, temperature 0, seed 0.

    Its model card (price, speed, quality) is ``mv.vllm_model.MODEL_SPECS``.
    """
    return Model(
        f"openai/{name}", api_base=base_url, temperature=0.0, seed=0, max_tokens=max_tokens,
        model_specs=dict(VLLM_MODEL_SPECS),
    )


class _PhysicalAnnotatedReuse(LLMFilter):
    """Method "baseline": judge Q with the LLM on every row the view leaves undecided."""

    # Logical operator of the same relation; its constructor validates the arguments.
    _logical_class: type
    # Rows whose stored decision equals this value are undecided.
    _llm_decision: bool
    # Result of the other rows.
    _direct_result: bool

    def __init__(
        self, filter, stored_predicate, relation, datasource, view_id, view_version,
        source_key, filter_node_id, decision_field, reuse_model, method=BASELINE_REUSE_METHOD,
        api_key_env="SEMMV_JUDGE_API_KEY", **kwargs,
    ):
        if method != BASELINE_REUSE_METHOD:
            raise ValueError(
                f"Unsupported {self._logical_class.__name__} method: {method!r}; "
                f"the {ALGO_REUSE_METHOD!r} method is a separate operator (_PhysicalAnnotatedReuseAlgo)."
            )
        context = dict(
            filter=filter, stored_predicate=stored_predicate, relation=relation,
            datasource=datasource, view_id=view_id, view_version=view_version,
            source_key=source_key, filter_node_id=filter_node_id, decision_field=decision_field,
        )
        # Constructed only to validate the arguments.
        self._logical_class(**context, input_schema=kwargs.get("input_schema"),
                            output_schema=kwargs.get("output_schema"), depends_on=kwargs.get("depends_on"))
        if getattr(datasource, "view_version", None) != view_version:
            raise ValueError(f"{self._logical_class.__name__} datasource version differs from its bound MV version.")
        self.method = method
        self.api_key_env = api_key_env
        self.reuse_model = reuse_model
        self._binding = {k: v for k, v in context.items() if k not in {"filter", "datasource"}}
        self.datasource = datasource
        self.source_key = source_key
        self._decisions = {}
        for index in range(len(datasource)):
            row = datasource[index]
            key, decision = row[source_key], row[decision_field]
            if not is_scalar(key) or pd.isna(key) or not str(key).strip() or not isinstance(decision, bool):
                raise ValueError("MV source keys must be non-null and decisions must be Boolean.")
            key = str(key)
            if key in self._decisions:
                raise ValueError(f"Duplicate MV source key: {key!r}")
            self._decisions[key] = decision

        # The model and the prompt strategy are fixed, whatever the caller (or a copy) passes.
        for name in ("model", "prompt_strategy", "reasoning_effort"):
            kwargs.pop(name, None)
        super().__init__(filter=filter, model=reuse_model, prompt_strategy=PromptStrategy.FILTER_NO_REASONING,
                         reasoning_effort="disable", **kwargs)
        self.generator.api_key_env = api_key_env

    # The query processor reads view_id and view_version to find, and rebind after a refresh, the views of a plan.
    @property
    def view_id(self) -> str:
        return self._binding["view_id"]

    @property
    def view_version(self) -> str:
        return self._binding["view_version"]

    # The query processor reads the relation when it records the reuse for the maintenance history.
    @property
    def relation(self):
        return self._binding["relation"]

    @property
    def relation_name(self) -> str:
        return self._logical_class._relation_name

    def undecided_share(self) -> float:
        """Fraction of the view's rows that are undecided, counted from the stored decisions (default if empty)."""
        if not self._decisions:
            return undecided_share(self._llm_decision)
        return sum(1 for d in self._decisions.values() if d is self._llm_decision) / len(self._decisions)

    def llm_share(self, method: str | None = None) -> float:
        """Assumed fraction of input rows the given method (default: this operator's) sends to the LLM."""
        return reuse_llm_share(self.relation_name, self.undecided_share(), method or self.method)

    def naive_cost_estimates(self, source_op_cost_estimates, method: str | None = None):
        llm_estimates = super().naive_cost_estimates(source_op_cost_estimates)
        return annotated_reuse_estimates(
            source_op_cost_estimates, llm_estimates,
            undecided_share=self.undecided_share(), direct_pass=self._direct_result,
            llm_share=self.llm_share(method),
            score_share=reuse_score_share(self.undecided_share(), method or self.method),
        )

    def get_id_params(self):
        return {**super().get_id_params(), **self._binding, "method": self.method,
                "api_base": self.model.api_base}

    def get_op_params(self):
        return {**super().get_op_params(), **self._binding,
                "datasource": self.datasource, "method": self.method, "api_key_env": self.api_key_env,
                "reuse_model": self.reuse_model}

    def needs_llm(self, candidate) -> bool:
        """Whether the view leaves this row undecided (otherwise its result is ``_direct_result``)."""
        key = candidate.to_dict()[self.source_key]
        if key is None or str(key) not in self._decisions:
            raise ValueError(f"Input source key is absent from the bound MV: {key!r}")
        return self._decisions[str(key)] is self._llm_decision

    def judge(self, candidate):
        """Judge Q on one row with one LLM request."""
        return super().filter(candidate)

    def filter(self, candidate):
        if not self.needs_llm(candidate):
            return {"passed_operator": self._direct_result}, GenerationStats()
        return self.judge(candidate)


class _PhysicalAnnotatedReuseAlgo(AggregateOp):
    """Method "algo": rank the undecided rows with ``algo.scorer`` and judge only the uncertain middle of the ranking.

    A blocking operator: it receives every input row in one call. Unjudged rows above the judged band pass
    ("accepted"), unjudged rows below it are rejected ("skipped"). ``last_run`` holds the summary of the last call.
    """

    # Baseline operator of the same relation; it holds the stored decisions and judges the rows.
    _baseline_class: type[_PhysicalAnnotatedReuse]

    def __init__(self, *, algo: ReuseAlgoConfig | None = None, method: str = ALGO_REUSE_METHOD, **kwargs):
        if method != ALGO_REUSE_METHOD:
            raise ValueError(f"{type(self).__name__} implements only the {ALGO_REUSE_METHOD!r} method, not {method!r}.")
        algo = ReuseAlgoConfig() if algo is None else algo
        if not isinstance(algo, ReuseAlgoConfig):
            raise TypeError("algo must be a ReuseAlgoConfig")
        self._judge_op = self._baseline_class(method=BASELINE_REUSE_METHOD, **kwargs)
        for name in ("model", "prompt_strategy", "reasoning_effort"):
            kwargs.pop(name, None)
        super().__init__(**kwargs)
        self.algo = algo
        self.method = ALGO_REUSE_METHOD
        self.filter_obj = self._judge_op.filter_obj
        self.desc = self._judge_op.desc
        self.last_run = None

    def __str__(self):
        op = super().__str__()
        op += f"    Filter: {str(self.filter_obj)}\n"
        return op

    @property
    def relation_name(self) -> str:
        return self._judge_op.relation_name

    @property
    def view_id(self) -> str:
        return self._judge_op.view_id

    @property
    def view_version(self) -> str:
        return self._judge_op.view_version

    @property
    def relation(self):
        return self._judge_op.relation

    @property
    def model(self) -> Model:
        return self._judge_op.model

    def get_model_name(self):
        return self._judge_op.get_model_name()

    def naive_cost_estimates(self, source_op_cost_estimates):
        return self._judge_op.naive_cost_estimates(source_op_cost_estimates, method=ALGO_REUSE_METHOD)

    def get_id_params(self):
        return {**self._judge_op.get_id_params(), "method": ALGO_REUSE_METHOD, "algo": repr(self.algo)}

    def get_op_params(self):
        params = self._judge_op.get_op_params()
        for name in ("method", "model", "prompt_strategy", "reasoning_effort"):
            params.pop(name, None)
        return {**params, **super().get_op_params(), "algo": self.algo}

    def _text(self, candidate) -> str:
        row = candidate.to_dict()
        fields = self._judge_op.get_input_fields()
        if len(fields) == 1:
            return str(row[fields[0]])
        return "\n".join(f"{f}: {row[f]}" for f in fields)

    def _judge_one(self, rows, results):
        """Return a thread-safe ``judge(i) -> bool`` that stores the answer, statistics and seconds of row ``i``."""
        def one(i):
            started = time.time()
            answers, stats = self._judge_op.judge(rows[i])
            results[i] = (answers, stats, time.time() - started)
            return bool(answers["passed_operator"])
        return one

    def __call__(self, candidates):
        undecided = [c for c in candidates if self._judge_op.needs_llm(c)]
        texts = [self._text(c) for c in undecided]
        predicate = self.filter_obj.filter_condition
        results = {}

        started = time.time()
        scores = np.asarray(self.algo.scorer(texts, predicate), dtype=float) if undecided else np.zeros(0)
        if scores.shape != (len(undecided),):
            raise ValueError("scorer must return one score per undecided row")
        rank_seconds = time.time() - started
        judge_started = time.time()
        run = two_sided_pipelined(scores, self._judge_one(undecided, results), self.algo.stop,
                                  self.algo.judge_concurrency)
        judge_seconds = time.time() - judge_started
        order = np.argsort(-scores, kind="stable")
        accepted = {int(i) for i in run.accepted}
        summary = dict(calls=run.calls, rounds=run.rounds, accepted=len(accepted),
                       stopped_early=run.calls < len(undecided), checks=run.checks,
                       est_precision=run.est_precision, est_recall=run.est_recall)

        ranks = {int(i): pos for pos, i in enumerate(order, 1)}
        position = {id(c): i for i, c in enumerate(undecided)}
        share = rank_seconds / len(undecided) if undecided else 0.0
        records, stats = [], []
        for candidate in candidates:
            i = position.get(id(candidate))
            if i is None:
                passed, gen, seconds = self._judge_op._direct_result, GenerationStats(), 0.0
                answer = {"passed_operator": passed, "reuse": "mv"}
            elif i in results:
                answers, gen, seconds = results[i]
                passed = bool(answers["passed_operator"])
                answer = {**answers, "reuse": "judged", "rank": ranks[i]}
            elif i in accepted:
                passed, gen, seconds = True, GenerationStats(), 0.0
                answer = {"passed_operator": True, "reuse": "accepted", "rank": ranks[i]}
            else:
                passed, gen, seconds = False, GenerationStats(), 0.0
                answer = {"passed_operator": False, "reuse": "skipped", "rank": ranks[i]}
            if i is not None:
                seconds += share
            record_set = FilterOp._create_record_set(self, candidate, passed, gen, seconds, answer)
            records.extend(record_set.data_records)
            stats.extend(record_set.record_op_stats)

        self.last_run = dict(
            inputs=len(candidates), undecided=len(undecided), method="two_sided",
            rank_seconds=rank_seconds, judge_seconds=judge_seconds, concurrency=self.algo.judge_concurrency, **summary,
        )
        return DataRecordSet(records, stats, input=candidates)
