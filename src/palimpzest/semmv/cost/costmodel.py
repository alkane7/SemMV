"""Cost estimates of the view-based operators, and of a query's plan without SemMV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from palimpzest.constants import LOCAL_SCAN_TIME_PER_KB, NAIVE_EST_FILTER_SELECTIVITY
from palimpzest.core.data.dataset import Dataset
from palimpzest.core.models import OperatorCostEstimates, PlanCost, SentinelPlanStats
from palimpzest.query.processor.config import QueryProcessorConfig

if TYPE_CHECKING:
    from palimpzest.query.optimizer.cost_model import BaseCostModel
    from palimpzest.query.optimizer.plan import PhysicalPlan


@dataclass(frozen=True)
class QueryCostEstimate:
    """Cost estimate for the physical plan selected by the query policy."""

    cost_usd: float
    time_secs: float
    quality: float
    output_cardinality: float
    plan_cost: PlanCost
    physical_plan: PhysicalPlan


@dataclass(frozen=True)
class ReuseCostEstimate:
    """Estimated cost of a query without reuse and of the view-based plan selected for it."""

    reexecution_cost_usd: float
    reuse_cost_usd: float

def estimate_query_cost(
    query: Dataset,
    config: QueryProcessorConfig | None = None,
    *,
    cost_model: BaseCostModel | None = None,
    sentinel_plan_stats: SentinelPlanStats | None = None,
) -> QueryCostEstimate:
    """Optimize ``query`` with SemMV disabled and return the estimated cost of the selected plan, without executing it.

    Without ``cost_model``, a ``SampleBasedCostModel`` built from ``sentinel_plan_stats`` is used; it applies the
    operators' naive estimates when no statistics are given.
    """
    # Imported here to avoid a circular import with the optimizer rules.
    from palimpzest.query.optimizer.cost_model import SampleBasedCostModel
    from palimpzest.query.optimizer.optimizer import Optimizer
    from palimpzest.query.processor.query_processor_factory import QueryProcessorFactory

    if not isinstance(query, Dataset):
        raise TypeError("query must be a Dataset.")
    if cost_model is not None and sentinel_plan_stats is not None:
        raise ValueError("Pass either cost_model or sentinel_plan_stats, not both.")

    local_config = (config or QueryProcessorConfig()).copy()
    if local_config.policy is None:
        raise ValueError("QueryProcessorConfig.policy is required for cost estimation.")

    local_config.sentinel_execution_strategy = None
    # Estimation must not call the validation judges.
    local_config.semmv.enabled = False
    local_config = QueryProcessorFactory._normalize_strategies(local_config)
    local_config = QueryProcessorFactory._normalize_models(local_config)
    if not local_config.available_models:
        raise ValueError("At least one available model is required for optimization.")

    query_copy = query.copy()
    if not local_config.enforce_types:
        query_copy.relax_types()
    query_copy._generate_unique_logical_op_ids()

    selected_cost_model = cost_model or SampleBasedCostModel(sentinel_plan_stats)
    optimizer = Optimizer(
        cost_model=selected_cost_model,
        **local_config.to_dict(),
    )
    plans = optimizer.optimize(query_copy)
    if not plans:
        raise RuntimeError("Optimizer returned no physical plans.")

    physical_plan = plans[0]
    plan_cost = physical_plan.plan_cost
    output_cardinality = plan_cost.op_estimates.cardinality if plan_cost.op_estimates is not None else 0.0
    return QueryCostEstimate(
        cost_usd=plan_cost.cost,
        time_secs=plan_cost.time,
        quality=plan_cost.quality,
        output_cardinality=output_cardinality,
        plan_cost=plan_cost,
        physical_plan=physical_plan,
    )


DECISION_LOOKUP_MARKER = "_semmv_decision_lookup"
# Seconds per input row of a filter that looks up a view's stored decision (the executor's per-record overhead).
DEFAULT_LOOKUP_TIME = 0.0008
DEFAULT_VIEW_SELECTIVITY = NAIVE_EST_FILTER_SELECTIVITY
DEFAULT_CONDITIONAL_SELECTIVITY = NAIVE_EST_FILTER_SELECTIVITY

# Physical methods of subset / superset / exclusive reuse: "baseline" sends every undecided row to the LLM, "algo"
# is the two-sided scan algorithm (reuse/two_sided.py).
BASELINE_REUSE_METHOD = "baseline"
ALGO_REUSE_METHOD = "algo"
REUSE_METHODS = (BASELINE_REUSE_METHOD, ALGO_REUSE_METHOD)
DEFAULT_REUSE_METHOD = ALGO_REUSE_METHOD

# Assumed fraction of the undecided rows that "algo" sends to the LLM, keyed by SemanticRelation name.
ALGO_LLM_CALL_RATIO = {
    "SUBSET": 0.70,
    "SUPERSET": 0.64,
    "EXCLUSIVE": 0.62,
}

# Assumed seconds "algo" spends scoring one undecided row with the reranker.
ALGO_SCORE_TIME_PER_ROW = 0.003


def mv_scan_estimates(datasource, input_record_size_in_bytes: int | float) -> OperatorCostEstimates:
    """Estimate a scan of a stored view; a stale view also pays its refresh (``datasource.semmv_refresh``).

    The refresh cost and time are divided by the number of scanned rows, so a plan that scans the view pays them once.
    """
    cardinality = len(datasource)
    refresh = getattr(datasource, "semmv_refresh", None)
    refresh_cost = refresh_time = 0.0
    # An empty view carries no refresh cost.
    if refresh is not None and cardinality > 0:
        refresh_cost = refresh.cost_usd / cardinality
        refresh_time = refresh.time_secs / cardinality
    return OperatorCostEstimates(
        cardinality=cardinality,
        time_per_record=LOCAL_SCAN_TIME_PER_KB * input_record_size_in_bytes / 1024.0 + refresh_time,
        cost_per_record=refresh_cost,
        quality=1.0,
    )


def decision_lookup_estimates(input_estimates: OperatorCostEstimates) -> OperatorCostEstimates:
    return OperatorCostEstimates(
        cardinality=input_estimates.cardinality * DEFAULT_VIEW_SELECTIVITY,
        time_per_record=DEFAULT_LOOKUP_TIME,
        cost_per_record=0.0,
        quality=1.0,
    )


def undecided_share(llm_decision: bool) -> float:
    """Assumed fraction of input rows the view leaves undecided.

    ``llm_decision`` is the stored decision of the rows that need judging: True for SUBSET, False for SUPERSET and
    EXCLUSIVE.
    """
    return DEFAULT_VIEW_SELECTIVITY if llm_decision else 1.0 - DEFAULT_VIEW_SELECTIVITY


def reuse_llm_share(relation: str, undecided: float, method: str = BASELINE_REUSE_METHOD) -> float:
    """Assumed fraction of input rows sent to the LLM by the given physical method."""
    if method == BASELINE_REUSE_METHOD:
        return undecided
    if method == ALGO_REUSE_METHOD:
        try:
            return undecided * ALGO_LLM_CALL_RATIO[relation]
        except KeyError:
            raise ValueError(f"No algo LLM call ratio for relation {relation!r}.") from None
    raise ValueError(f"Unsupported reuse method: {method!r}")


def reuse_score_share(undecided: float, method: str = BASELINE_REUSE_METHOD) -> float:
    """Assumed fraction of input rows the given physical method scores before judging."""
    return undecided if method == ALGO_REUSE_METHOD else 0.0


def annotated_reuse_estimates(
    input_estimates: OperatorCostEstimates,
    llm_estimates: OperatorCostEstimates,
    *,
    undecided_share: float,
    direct_pass: bool,
    llm_share: float | None = None,
    score_share: float = 0.0,
) -> OperatorCostEstimates:
    """Per-input-row estimates of subset / superset / exclusive reuse, from the LLM filter's ``llm_estimates``.

    All shares are fractions of the input rows: ``undecided_share`` is left undecided by the view (the other rows
    pass when ``direct_pass`` is true), ``llm_share`` is sent to the LLM (default: ``undecided_share``) and
    ``score_share`` is scored by the reranker.
    """
    if llm_share is None:
        llm_share = undecided_share
    direct_share = 1.0 - undecided_share
    return OperatorCostEstimates(
        cardinality=input_estimates.cardinality * (
            (direct_share if direct_pass else 0.0) + undecided_share * DEFAULT_CONDITIONAL_SELECTIVITY
        ),
        time_per_record=(
            DEFAULT_LOOKUP_TIME + llm_share * llm_estimates.time_per_record
            + score_share * ALGO_SCORE_TIME_PER_ROW
        ),
        cost_per_record=llm_share * llm_estimates.cost_per_record,
        quality=llm_estimates.quality,
    )


