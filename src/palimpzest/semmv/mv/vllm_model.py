"""Model card of the execution model served on vLLM.

Price, speed and quality come from the Llama-3.3-70B entry of Palimpzest's model catalog; the catalog's provider is
not copied. The row judge of view reuse uses the same card, so it is priced like a fresh semantic filter.
"""

from __future__ import annotations

PZ_CATALOG_MODEL = "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo"
_CATALOG_KEYS = (
    "usd_per_input_token",
    "usd_per_output_token",
    "seconds_per_output_token",
    "MMLU_Pro_score",
    "is_text_model",
    "is_vision_model",
    "is_audio_model",
    "is_reasoning_model",
    "is_llama_model",
    "is_embedding_model",
)


def catalog_model_specs(catalog_model: str = PZ_CATALOG_MODEL) -> dict:
    """Return the specs of ``catalog_model`` from Palimpzest's model catalog."""
    from palimpzest.utils.model_info_helpers import ModelMetricsManager

    specs = ModelMetricsManager().get_model_metrics(catalog_model)
    if not specs:
        raise ValueError(f"palimpzest's model catalog has no entry {catalog_model!r}.")
    return {key: specs[key] for key in _CATALOG_KEYS if key in specs}


MODEL_SPECS = catalog_model_specs()
