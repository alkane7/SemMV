from __future__ import annotations

from dataclasses import replace
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from palimpzest.constants import Model
from palimpzest.policy import MaxQuality, Policy
from palimpzest.semmv.config import SemMVConfig


class ExecutionOrigin(str, Enum):
    """Identify why a query is executing for workload-accounting purposes."""

    USER_QUERY = "user_query"
    MV_CREATION = "mv_creation"
    MV_MAINTENANCE = "mv_maintenance"


# TODO: Add description for each field.
class QueryProcessorConfig(BaseModel):
    """Shared context for query processors"""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Optional SemMV extension; disabled by default.
    semmv: SemMVConfig = Field(default_factory=SemMVConfig)
    execution_origin: ExecutionOrigin = Field(default=ExecutionOrigin.USER_QUERY)

    # execution and optimization flags
    execution_strategy: str = Field(default="parallel")              # substituted with ExecutionStrategyType
    sentinel_execution_strategy: str | None = Field(default="auto")  # substituted with SentinelExecutionStrategyType
    optimizer_strategy: str = Field(default="pareto")                # substituted with OptimizationStrategyType

    # general execution flags
    policy: Policy = Field(default_factory=MaxQuality)
    enforce_types: bool = Field(default=False)
    scan_start_idx: int = Field(default=0)
    num_samples: int | None = Field(default=None)
    verbose: bool = Field(default=False)
    progress: bool = Field(default=True)
    available_models: list[Model | str] | None = Field(default=None)
    remove_models: list[Model] | None = Field(default=None)
    max_workers: int | None = Field(default=64)
    join_parallelism: int = Field(default=64)
    batch_size: int | None = Field(default=None)
    reasoning_effort: str = Field(default="default")  # Gemini: "disable", "low", "medium", "high"
    use_vertex: bool = Field(default=False)  # Whether to use Vertex models for Gemini or Google models
    use_azure: bool = Field(default=False)  # Whether to use Azure for OpenAI models
    gemini_credentials_path: str | None = Field(default=None)  # Path to Gemini credentials file
    azure_endpoint: str | None = Field(default=None)  # Azure endpoint URL (AZURE_API_BASE)
    azure_api_version: str | None = Field(default=None)  # Azure API version

    # operator flags
    allow_bonded_query: bool = Field(default=True)
    allow_model_selection: bool = Field(default=True)
    allow_rag_reduction: bool = Field(default=True)
    allow_mixtures: bool = Field(default=True)
    allow_critic: bool = Field(default=True)
    allow_split_merge: bool = Field(default=False)
    use_final_op_quality: bool = Field(default=False)

    # sentinel optimization flags
    k: int = Field(default=6)
    j: int = Field(default=4)
    sample_budget: int = Field(default=100)
    sample_cost_budget: float | None = Field(default=None)
    seed: int = Field(default=42)
    exp_name: str | None = Field(default=None)
    priors: dict | None = Field(default=None)
    dont_use_priors: bool = Field(default=False)

    def to_dict(self) -> dict:
        """Convert the config to a dict. ``semmv`` stays a ``SemMVConfig``: its nested configs cannot be
        rebuilt from the dicts ``model_dump`` would produce."""
        data = self.model_dump()
        data["semmv"] = replace(self.semmv)
        return data

    def copy(self) -> QueryProcessorConfig:
        """Create a copy of the config."""
        return QueryProcessorConfig(**self.to_dict())
