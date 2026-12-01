import logging

from palimpzest.constants import Model
from palimpzest.core.data.dataset import Dataset
from palimpzest.core.elements.records import DataRecord, DataRecordCollection
from palimpzest.core.models import ExecutionStats, PlanStats
from palimpzest.policy import Policy
from palimpzest.query.execution.execution_strategy import ExecutionStrategy, SentinelExecutionStrategy
from palimpzest.query.optimizer.cost_model import SampleBasedCostModel
from palimpzest.query.optimizer.optimizer import Optimizer
from palimpzest.query.optimizer.optimizer_strategy_type import OptimizationStrategyType
from palimpzest.query.optimizer.plan import PhysicalPlan, SentinelPlan
from palimpzest.query.processor.config import ExecutionOrigin
from palimpzest.utils.hash_helpers import hash_for_id
from palimpzest.validator.validator import Validator

logger = logging.getLogger(__name__)

# Fallback re-plans allowed when a selected plan cannot be rebound safely.
MAX_SEMMV_REPLANS = 3


def _plan_view_versions(plan: PhysicalPlan) -> dict[str, str | None]:
    """Return the MV id and bound version of every MV the plan reads."""
    versions: dict[str, str | None] = {}
    for operator in plan:
        view_id = getattr(operator, "view_id", None)
        if isinstance(view_id, str) and view_id.strip():
            versions.setdefault(view_id, getattr(operator, "view_version", None))
    return versions


def _view_states(view_versions: dict[str, str | None], freshness) -> dict[str, str]:
    """Classify each planned view; without a freshness check, trust the plan."""
    if freshness is None:
        return dict.fromkeys(view_versions, "current")
    return {view_id: freshness(view_id, version) for view_id, version in view_versions.items()}


def _rebind_refreshed_plan(plan: PhysicalPlan, states: dict[str, str], view_rebinder) -> PhysicalPlan:
    """Recreate ``plan`` with the current snapshots of refreshed views, keeping the optimizer's physical
    choices and costs. Operators and plan nodes are rebuilt so that their ids and topology maps stay valid."""
    if not isinstance(plan, PhysicalPlan):
        raise TypeError("Refreshed MV plans must be PhysicalPlan instances.")

    rebound_datasources: dict[tuple[str, type], object] = {}

    def rebound_datasource(view_id: str, schema: type):
        cache_key = (view_id, schema)
        if cache_key not in rebound_datasources:
            rebound_datasources[cache_key] = view_rebinder(view_id, schema)
        return rebound_datasources[cache_key]

    def rebuild(node: PhysicalPlan) -> PhysicalPlan:
        operator = node.operator
        # An equivalent rewrite filters by a decision index built at planning time; rebuild it here.
        filter_obj = getattr(operator, "filter_obj", None)
        decision_fn = getattr(filter_obj, "filter_fn", None)
        decision_view_id = getattr(decision_fn, "semmv_view_id", None)
        if isinstance(decision_view_id, str) and states.get(decision_view_id) == "refreshed":
            datasource = rebound_datasource(decision_view_id, operator.input_schema)
            params = operator.get_op_params()
            params["filter"] = type(filter_obj)(
                filter_condition=filter_obj.filter_condition,
                filter_fn=decision_fn.semmv_rebuild(datasource),
            )
            operator = type(operator)(**params)
        view_id = getattr(operator, "view_id", None)
        if isinstance(view_id, str) and states.get(view_id) == "refreshed":
            params = operator.get_op_params()
            if "datasource" not in params or "view_version" not in params:
                raise TypeError(
                    f"MV operator {type(operator).__name__} cannot be rebound safely."
                )
            datasource = rebound_datasource(view_id, operator.output_schema)
            rebound_version = getattr(datasource, "view_version", None)
            if not isinstance(rebound_version, str) or not rebound_version.strip():
                raise ValueError("Rebound MV datasource has no valid view version.")
            params["datasource"] = datasource
            params["view_version"] = rebound_version
            operator = type(operator)(**params)
        return PhysicalPlan(
            operator=operator,
            subplans=[rebuild(subplan) for subplan in node.subplans],
            plan_cost=node.plan_cost,
        )

    return rebuild(plan)


class QueryProcessor:
    """
    Processes queries through the complete pipeline:
    1. Optimization phase: Plan generation and selection
    2. Execution phase: Plan execution and result collection
    3. Result phase: Statistics gathering and result formatting
    """

    def __init__(
        self,
        dataset: Dataset,
        optimizer: Optimizer,
        execution_strategy: ExecutionStrategy,
        sentinel_execution_strategy: SentinelExecutionStrategy | None,
        num_samples: int | None = None,
        train_dataset: dict[str, Dataset] | None = None,
        validator: Validator | None = None,
        scan_start_idx: int = 0,
        verbose: bool = False,
        progress: bool = True,
        max_workers: int | None = None,
        policy: Policy | None = None,
        available_models: list[Model] | None = None,
        query_config=None,
        execution_origin: ExecutionOrigin = ExecutionOrigin.USER_QUERY,
        **kwargs,  # needed in order to provide compatibility with QueryProcessorConfig
    ):
        """
        Initialize QueryProcessor with optional custom components.

        Args:
            dataset: Dataset to process
            TODO
        """
        self.dataset = dataset
        self.optimizer = optimizer
        self.execution_strategy = execution_strategy
        self.sentinel_execution_strategy = sentinel_execution_strategy
        self.num_samples = num_samples
        self.train_dataset = train_dataset
        self.validator = validator
        self.scan_start_idx = scan_start_idx
        self.verbose = verbose
        self.progress = progress
        self.max_workers = max_workers
        self.policy = policy
        self.available_models = available_models
        self.query_config = query_config
        self.execution_origin = execution_origin

        if self.verbose:
            print("Available models: ", self.available_models)

        logger.info(f"Initialized QueryProcessor {self.__class__.__name__}")
        logger.debug(f"QueryProcessor initialized with config: {self.__dict__}")

    def execution_id(self) -> str:
        """
        Hash of the class parameters.
        """
        id_str = ""
        for attr, value in self.__dict__.items():
            if not attr.startswith("_"):
                id_str += f"{attr}={value},"

        return hash_for_id(id_str)

    def _create_sentinel_plan(self, train_dataset: dict[str, Dataset] | None) -> SentinelPlan:
        """
        Generates and returns a SentinelPlan for the given dataset.
        """
        # create a new optimizer and update its strategy to SENTINEL
        optimizer = self.optimizer.deepcopy_clean()
        optimizer.update_strategy(OptimizationStrategyType.SENTINEL)

        # create copy of dataset, but change its root Dataset(s) to the validation Dataset(s)
        dataset = self.dataset.copy()
        if train_dataset is not None:
            dataset._set_root_datasets(train_dataset)
            dataset._generate_unique_logical_op_ids()

        # get the sentinel plan for the given dataset
        sentinel_plans = optimizer.optimize(dataset)
        sentinel_plan = sentinel_plans[0]

        return sentinel_plan

    def _execute_best_plan(
        self,
        dataset: Dataset,
        optimizer: Optimizer,
    ) -> tuple[list[DataRecord], list[PlanStats], PhysicalPlan]:
        """Optimize, refresh only the views the selected plan uses, then execute.

        A refresh stores a new view version; the plan is recreated with that snapshot instead of optimizing
        again. A view that stays stale, whose maintenance fails, or whose plan cannot be rebound falls back to
        bounded re-planning.
        """
        from palimpzest.semmv.mv.view_access import ViewMaintenanceUnavailableError

        runtime = optimizer.semmv_runtime
        coordinator = None if runtime is None else runtime.view_access_coordinator
        freshness = None if runtime is None else getattr(runtime, "view_freshness", None)
        view_rebinder = None if runtime is None else getattr(runtime, "view_rebinder", None)
        excluded_view_ids: set[str] = set()
        replans = 0
        # Views any selected plan used, even if later excluded (diagnostics).
        self._semmv_attempted_view_ids: set[str] = set()
        while True:
            optimizer.semmv_excluded_view_ids = frozenset(excluded_view_ids)
            final_plan = optimizer.optimize(dataset)[0]
            view_versions = _plan_view_versions(final_plan)
            self._semmv_attempted_view_ids.update(view_versions)
            if coordinator is None or not view_versions:
                records, plan_stats = self.execution_strategy.execute_plan(plan=final_plan)
                return records, [plan_stats], final_plan

            executing = False
            try:
                with coordinator.query_access(set(view_versions)):
                    states = _view_states(view_versions, freshness)
                    if all(state == "current" for state in states.values()):
                        executing = True
                        records, plan_stats = self.execution_strategy.execute_plan(plan=final_plan)
                        return records, [plan_stats], final_plan
                    if (
                        callable(view_rebinder)
                        and all(state in {"current", "refreshed"} for state in states.values())
                    ):
                        try:
                            rebound_plan = _rebind_refreshed_plan(
                                final_plan,
                                states,
                                view_rebinder,
                            )
                        except (OSError, TypeError, ValueError, KeyError) as exc:
                            logger.warning(
                                "Could not rebind a refreshed SemMV plan; re-planning: %s",
                                exc,
                            )
                        else:
                            executing = True
                            records, plan_stats = self.execution_strategy.execute_plan(
                                plan=rebound_plan
                            )
                            return records, [plan_stats], rebound_plan
            except ViewMaintenanceUnavailableError as exc:
                if executing:
                    raise
                logger.warning("SemMV maintenance failed for a selected view; re-planning: %s", exc)
                states = _view_states(view_versions, freshness)

            # The plan could not run on its views: exclude stale views now, bound other fallbacks by the cap.
            replans += 1
            unusable = {view_id for view_id, state in states.items() if state == "stale"}
            if replans > MAX_SEMMV_REPLANS:
                # After the cap, plan without these views; exclusion only grows, so this terminates.
                unusable = set(view_versions)
            excluded_view_ids.update(unusable)

    def _record_selected_semmv_rewrite(
        self,
        final_plan: PhysicalPlan,
        execution_id: str,
    ) -> None:
        """Record one successfully executed, single-view reuse plan."""
        if self.execution_origin is not ExecutionOrigin.USER_QUERY:
            return
        runtime = self.optimizer.semmv_runtime
        observer = None if runtime is None else runtime.rewrite_observer
        if not callable(observer) or self.query_config is None:
            return

        bindings: dict[str, tuple[str, str]] = {}
        for operator in final_plan:
            view_id = getattr(operator, "view_id", None)
            if not isinstance(view_id, str) or not view_id.strip():
                continue
            relation = getattr(operator, "relation", None)
            relation_name = getattr(relation, "value", None)
            if relation_name is not None:
                bindings[view_id] = (str(relation_name), "annotated_source_rewrite")
            else:
                bindings.setdefault(view_id, ("equivalent", "annotated_source_rewrite"))

        # A plan that reads several views is not credited: the saving cannot be split between them.
        if len(bindings) != 1:
            return

        try:
            from palimpzest.semmv.cost.costmodel import ReuseCostEstimate, estimate_query_cost

            fresh_config = self.query_config.copy()
            fresh_config.semmv.enabled = False
            fresh = estimate_query_cost(
                self.dataset,
                fresh_config,
                cost_model=self.optimizer.cost_model,
            )
            view_id, (relation, strategy) = next(iter(bindings.items()))
            observer(
                view_id,
                ReuseCostEstimate(
                    reexecution_cost_usd=fresh.cost_usd,
                    reuse_cost_usd=final_plan.plan_cost.cost,
                ),
                query_execution_id=execution_id,
                relation=relation,
                strategy=strategy,
                metadata={
                    "fresh_plan_id": fresh.physical_plan.plan_id,
                    "reuse_plan_id": final_plan.plan_id,
                    "cost_source": "optimizer_estimate",
                },
            )
        except Exception as exc:  # noqa: BLE001 - history must not fail a successful query
            logger.warning("Could not record SemMV rewrite benefit: %s", exc)

    def _record_semmv_unselected_candidates(self, final_plan: PhysicalPlan, execution_id: str) -> None:
        """Report validated MV candidates the executed query did not reuse (diagnostic)."""
        if self.execution_origin is not ExecutionOrigin.USER_QUERY:
            return
        runtime = self.optimizer.semmv_runtime
        reporter = None if runtime is None else getattr(runtime, "unselected_candidate_reporter", None)
        if not callable(reporter):
            return
        try:
            reporter(
                execution_id,
                set(_plan_view_versions(final_plan)),
                set(getattr(self, "_semmv_attempted_view_ids", ())),
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics must not fail a successful query
            logger.warning("Could not record unselected SemMV candidates: %s", exc)

    def _record_semmv_query_completion(self, execution_id: str) -> None:
        """Advance the query-count workload clock after a successful query."""
        if self.execution_origin is not ExecutionOrigin.USER_QUERY:
            return
        runtime = self.optimizer.semmv_runtime
        observer = None if runtime is None else getattr(runtime, "query_completion_observer", None)
        if not callable(observer):
            return
        try:
            observer(execution_id=execution_id)
        except Exception as exc:  # noqa: BLE001 - accounting must not fail a successful query
            logger.warning("Could not record SemMV query completion: %s", exc)

    def execute(self) -> DataRecordCollection:
        logger.info(f"Executing {self.__class__.__name__}")

        # create execution stats
        execution_stats = ExecutionStats(execution_id=self.execution_id())
        execution_stats.start()

        # if the user provides a validator, we perform optimization
        if self.validator is not None:
            # create sentinel plan
            sentinel_plan = self._create_sentinel_plan(self.train_dataset)

            # generate sample execution data
            if self.train_dataset is not None:
                sentinel_plan_stats = self.sentinel_execution_strategy.execute_sentinel_plan(
                    sentinel_plan, self.train_dataset, self.validator
                )

            else:
                train_dataset = self.dataset._get_root_datasets()
                sentinel_plan_stats = self.sentinel_execution_strategy.execute_sentinel_plan(
                    sentinel_plan, train_dataset, self.validator
                )

            # update the execution stats to account for the work done in optimization
            execution_stats.add_plan_stats(sentinel_plan_stats)
            execution_stats.finish_optimization()

            # (re-)initialize the optimizer
            self.optimizer = self.optimizer.deepcopy_clean()

            # construct the CostModel with any sample execution data we've gathered
            cost_model = SampleBasedCostModel(sentinel_plan_stats, self.verbose)
            self.optimizer.update_cost_model(cost_model)

        # execute plan(s) according to the optimization strategy
        records, plan_stats, final_plan = self._execute_best_plan(self.dataset, self.optimizer)

        # update the execution stats to account for the work to execute the final plan
        execution_stats.add_plan_stats(plan_stats)
        execution_stats.finish()
        self._record_selected_semmv_rewrite(final_plan, execution_stats.execution_id)
        self._record_semmv_unselected_candidates(final_plan, execution_stats.execution_id)
        self._record_semmv_query_completion(execution_stats.execution_id)

        # construct and return the DataRecordCollection
        result = DataRecordCollection(records, execution_stats=execution_stats)
        logger.info(f"Done executing {self.__class__.__name__}")

        return result
