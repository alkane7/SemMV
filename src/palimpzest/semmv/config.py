from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from palimpzest.constants import Model
else:
    Model = Any


@dataclass
class SemMVConfig:
    """The query-time settings of SemMV (validation and reuse) and their defaults; the query processor builds
    the SemMV runtime from this object. Maintenance is configured on ``MaterializedViewPipeline``."""

    # Enables SemMV; when False, queries are planned and executed by Palimpzest alone.
    enabled: bool = False

    # Column that identifies source rows (non-null, unique, stable across versions); required when enabled.
    source_key: str | None = None

    # --- validation (reuse/validation) ---

    # Sentence-transformers model (hub name or local directory) that embeds the query and view predicates.
    embedding_model: Model | str = "BAAI/bge-large-en-v1.5"

    # Device the embedding model runs on.
    embedding_device: str = "cuda:0"

    # Minimum cosine similarity between the query predicate and a view predicate for the view to reach the judge.
    embedding_threshold: float = 0.55

    # LLM (a ``Model`` or a served model name) that judges the query-view relation and runs the counterexample check.
    execution_judge_model: Model | str = "llama-3.3-70b"

    # OpenAI-compatible endpoint of the relation judge and, unless ``reuse_model`` is set, of the row judge.
    judge_base_url: str = "http://127.0.0.1:8000/v1"

    # Environment variable holding the API key of the judge endpoint; the key "local" is sent when it is unset.
    judge_api_key_env: str = "SEMMV_JUDGE_API_KEY"

    # Maximum number of concurrent validation calls to the judge for one semantic filter of a query.
    relation_concurrency: int = 32

    # Runs the counterexample check on every reusable relation between two different predicate texts; a refuted
    # or unfinished check gives INDEPENDENT.
    relation_witness_check: bool = True

    # --- subset / superset / exclusive reuse ---

    # "algo": the two-sided scan algorithm judges part of the undecided rows; "baseline": every undecided row.
    partial_reuse_method: str = "algo"

    # Settings of "algo": a ReuseAlgoConfig, a dict keyed by "SUBSET" / "SUPERSET" / "EXCLUSIVE", or None (defaults).
    reuse_algo: Any | None = None

    # Served model name of the LLM that judges undecided rows, on ``judge_base_url``.
    reuse_judge_model: str = "llama-3.3-70b"
    # Maximum number of output tokens of one row judgment.
    reuse_judge_max_tokens: int = 1024

    # A ``palimpzest.constants.Model`` used as the row judge instead of the two fields above.
    reuse_model: Any | None = None

    # View access, required when enabled: an ``MVManager`` or an object with ``views(source)`` and
    # ``resolve(option, schema)``.
    backend: Any | None = None

    def __post_init__(self) -> None:
        from palimpzest.semmv.cost.costmodel import REUSE_METHODS
        from palimpzest.semmv.reuse.algo import validate_algo_config

        if self.partial_reuse_method not in REUSE_METHODS:
            raise ValueError(f"Unsupported partial_reuse_method: {self.partial_reuse_method!r}")
        validate_algo_config(self.reuse_algo)
        if not -1.0 <= self.embedding_threshold <= 1.0:
            raise ValueError("embedding_threshold must be between -1.0 and 1.0.")
        if not isinstance(self.relation_concurrency, int) or isinstance(self.relation_concurrency, bool) or self.relation_concurrency < 1:
            raise ValueError("relation_concurrency must be a positive integer.")
        if not isinstance(self.relation_witness_check, bool):
            raise ValueError("relation_witness_check must be a Boolean.")
        if not isinstance(self.judge_base_url, str) or not self.judge_base_url.strip():
            raise ValueError("judge_base_url must be a non-empty string.")
        if not isinstance(self.judge_api_key_env, str) or not self.judge_api_key_env.strip():
            raise ValueError("judge_api_key_env must be a non-empty string.")
        if not isinstance(self.reuse_judge_model, str) or not self.reuse_judge_model.strip():
            raise ValueError("reuse_judge_model must be a non-empty string.")
        if (isinstance(self.reuse_judge_max_tokens, bool) or not isinstance(self.reuse_judge_max_tokens, int)
                or self.reuse_judge_max_tokens < 1):
            raise ValueError("reuse_judge_max_tokens must be a positive integer.")
        if not self.enabled:
            return
        if not isinstance(self.source_key, str) or not self.source_key.strip():
            raise ValueError("SemMV requires source_key when enabled.")
        for name in ("embedding_model", "execution_judge_model"):
            if not getattr(self, name):
                raise ValueError(f"SemMV requires {name} when enabled.")

    def row_judge_model(self) -> Any:
        """Return the row judge: ``reuse_model`` if set, else ``reuse_judge_model`` on ``judge_base_url``."""
        if self.reuse_model is not None:
            return self.reuse_model
        from palimpzest.semmv.operators._phyannotatedreuse import vllm_judge_model

        return vllm_judge_model(self.reuse_judge_model, self.judge_base_url, self.reuse_judge_max_tokens)
