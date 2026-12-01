"""Row scoring and configuration of the two-sided scan algorithm (the "algo" reuse method).

A ``Scorer`` maps the texts of the undecided rows and the query predicate to one relevance score per row; the scan
itself is in reuse/two_sided.py. The default scorer is a local Qwen3-Reranker-4B (``DataParallelReranker``).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from numbers import Integral
from typing import Protocol

import numpy as np

from palimpzest.semmv.reuse.two_sided import TwoSidedConfig

# Instruction given to the reranker.
QWEN_PREDICATE = ("Rank documents by whether the evidence in the document satisfies the query's condition. "
                  "Respect conjunctions, alternatives, and exclusions. A topical mention alone is insufficient. "
                  "Do not assume facts that are not supported by the document.")


class Scorer(Protocol):
    def __call__(self, texts: Sequence[str], query: str) -> np.ndarray: ...


# Models loaded in this process, keyed by (scorer class, model name, device, cache_dir) and shared by all scorers.
_LOADED_MODELS: dict[tuple, tuple] = {}
_LOAD_LOCK = threading.Lock()


def _resolve_device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _load_once(key: tuple, loader: Callable[[], tuple]) -> tuple:
    with _LOAD_LOCK:
        if key not in _LOADED_MODELS:
            _LOADED_MODELS[key] = loader()
        return _LOADED_MODELS[key]


@dataclass(frozen=True)
class LocalQwen3RerankScorer:
    """Score rows with a local Qwen3-Reranker: logit("yes") - logit("no") at the last position of the model's template.

    The model is loaded on the first call (or by ``load()``) and kept for the lifetime of the process. With
    ``prefix_cache`` the token prefix shared by all rows of a call is run once and its key/value cache is reused.
    ``token_budget`` and ``max_batch`` bound the padded tokens and the rows of one forward batch.
    """
    model_name: str = "Qwen/Qwen3-Reranker-4B"
    instruction: str = QWEN_PREDICATE
    device: str | None = None
    cache_dir: str | None = None  # Hugging Face cache directory; None uses the default cache
    max_len: int = 8192
    token_budget: int = 20000
    max_batch: int = 256
    prefix_cache: bool = True

    PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
              'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def load(self) -> tuple:
        device = _resolve_device(self.device)

        def loader():
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_name, padding_side="left", cache_dir=self.cache_dir)
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype, cache_dir=self.cache_dir)
            return tok, model.to(device).eval(), device

        return _load_once((type(self).__name__, self.model_name, device, self.cache_dir), loader)

    def __call__(self, texts: Sequence[str], query: str) -> np.ndarray:
        import torch
        from transformers import DynamicCache

        tok, model, device = self.load()
        if not texts:
            return np.zeros(0)
        pre = tok.encode(self.PREFIX, add_special_tokens=False)
        suf = tok.encode(self.SUFFIX, add_special_tokens=False)
        yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
        head = model.get_output_embeddings().weight[[yes, no]]  # (2, hidden): output rows of "yes" and "no"
        strs = [f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {t}" for t in texts]
        room = self.max_len - len(pre) - len(suf)
        ids = tok(strs, add_special_tokens=False, truncation="longest_first", max_length=room, padding=False)["input_ids"]
        seqs = [pre + x + suf for x in ids]
        shared = 0
        if self.prefix_cache:  # longest common token prefix, leaving at least one token per row
            shared, first = min(len(s) for s in seqs) - 1, seqs[0]
            for s in seqs[1:]:
                k = 0
                while k < shared and s[k] == first[k]:
                    k += 1
                shared = k
        rest = [s[shared:] for s in seqs]
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        order = sorted(range(len(rest)), key=lambda i: len(rest[i]))
        out, i = np.zeros(len(rest)), 0
        with torch.no_grad():
            kv = None
            if shared:
                past = model.model(input_ids=torch.tensor([seqs[0][:shared]], device=device), use_cache=True).past_key_values
                kv = [(layer.keys, layer.values) for layer in past.layers]
            while i < len(order):
                j = i
                while j < len(order):
                    width = len(rest[order[j]])
                    if j > i and (width * (j - i + 1) > self.token_budget or j - i >= self.max_batch):
                        break
                    j += 1
                rows = order[i:j]
                n_rows, width = len(rows), len(rest[rows[-1]])
                input_ids = torch.full((n_rows, width), pad_id, dtype=torch.long)
                mask = torch.zeros((n_rows, shared + width), dtype=torch.long)
                mask[:, :shared] = 1
                for b, k in enumerate(rows):  # right padding
                    input_ids[b, :len(rest[k])] = torch.tensor(rest[k])
                    mask[b, shared:shared + len(rest[k])] = 1
                cache = DynamicCache([(k.expand(n_rows, -1, -1, -1), v.expand(n_rows, -1, -1, -1)) for k, v in kv]) if kv else None
                hidden = model.model(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                                     past_key_values=cache, use_cache=cache is not None).last_hidden_state
                last = torch.tensor([len(rest[k]) - 1 for k in rows], device=device)
                logits = (hidden[torch.arange(n_rows, device=device), last] @ head.T).float()
                out[rows] = (logits[:, 0] - logits[:, 1]).cpu().numpy()
                i = j
        return out

class DataParallelReranker:
    """A ``Scorer`` that runs one ``LocalQwen3RerankScorer`` per device in parallel, dealing the rows by text length.

    ``memory_fraction`` caps the GPU memory of this process on each device
    (``torch.cuda.set_per_process_memory_fraction``); the GPU cache is released after every call.
    """

    def __init__(self, devices: Sequence[str] = ("cuda:0",), token_budget: int = 20000,
                 memory_fraction: float | None = 26 / 80, **scorer_kwargs) -> None:
        self.devices = list(devices)
        if not self.devices:
            raise ValueError("devices must name at least one device")
        self.memory_fraction = memory_fraction
        self.scorers = [LocalQwen3RerankScorer(device=d, token_budget=token_budget, **scorer_kwargs) for d in self.devices]
        self._loaded = False

    def __repr__(self) -> str:  # deterministic: part of the physical operator's id
        return (f"DataParallelReranker(devices={self.devices!r}, memory_fraction={self.memory_fraction!r}, "
                f"scorer={self.scorers[0]!r})")

    def __eq__(self, other) -> bool:
        return (isinstance(other, DataParallelReranker) and self.devices == other.devices
                and self.memory_fraction == other.memory_fraction and self.scorers == other.scorers)

    def __hash__(self) -> int:
        return hash((tuple(self.devices), self.memory_fraction, tuple(self.scorers)))

    def load(self) -> None:
        import torch

        for scorer, device in zip(self.scorers, self.devices, strict=True):
            scorer.load()
            if self.memory_fraction is not None and device.startswith("cuda"):
                torch.cuda.set_per_process_memory_fraction(self.memory_fraction, torch.device(device))
        self._loaded = True

    def __call__(self, texts: Sequence[str], query: str) -> np.ndarray:
        import torch

        if not self._loaded:
            self.load()
        n, n_dev = len(texts), len(self.scorers)
        if n == 0:
            return np.zeros(0)
        by_len = sorted(range(n), key=lambda i: len(texts[i]))
        parts = [by_len[k::n_dev] for k in range(n_dev)]
        out = np.zeros(n)

        def run(k: int) -> None:
            idx = parts[k]
            if idx:
                out[idx] = self.scorers[k]([texts[i] for i in idx], query)
            if self.devices[k].startswith("cuda"):
                torch.cuda.empty_cache()

        with ThreadPoolExecutor(n_dev) as pool:
            list(pool.map(run, range(n_dev)))
        return out


def default_scorer() -> DataParallelReranker:
    """Return the default scorer: Qwen3-Reranker-4B on ``cuda:0``."""
    return DataParallelReranker()


@dataclass(frozen=True)
class ReuseAlgoConfig:
    """Settings of the two-sided scan algorithm for one reuse operator.

    ``scorer(texts, query) -> scores`` ranks the undecided rows (higher = more likely to satisfy the query);
    ``stop`` configures the scan and its stop rule; ``judge_concurrency`` is the number of concurrent LLM calls.
    """
    scorer: Scorer | None = field(default_factory=default_scorer)
    stop: TwoSidedConfig = field(default_factory=TwoSidedConfig)
    judge_concurrency: int = 32

    def __post_init__(self):
        if not isinstance(self.stop, TwoSidedConfig):
            raise TypeError("stop must be a TwoSidedConfig")
        if not callable(self.scorer):
            raise TypeError("scorer must be callable as scorer(texts, query) -> scores")
        if (isinstance(self.judge_concurrency, bool) or not isinstance(self.judge_concurrency, Integral)
                or self.judge_concurrency < 1):
            raise ValueError("judge_concurrency must be an integer >= 1")


ALGO_RELATIONS = ("SUBSET", "SUPERSET", "EXCLUSIVE")


def algo_config_for(config: ReuseAlgoConfig | dict | None, relation: str) -> ReuseAlgoConfig:
    """Return the configuration of ``relation`` from a shared config, a per-relation dict or None (defaults)."""
    if config is None:
        return ReuseAlgoConfig()
    if isinstance(config, ReuseAlgoConfig):
        return config
    return config.get(relation) or ReuseAlgoConfig()


def validate_algo_config(config) -> None:
    if config is None or isinstance(config, ReuseAlgoConfig):
        return
    if not isinstance(config, dict):
        raise TypeError("reuse_algo must be a ReuseAlgoConfig, a dict keyed by relation name, or None")
    unknown = set(config) - set(ALGO_RELATIONS)
    if unknown:
        raise ValueError(f"reuse_algo has unknown relations {sorted(unknown)}; expected {ALGO_RELATIONS}")
    for value in config.values():
        if not isinstance(value, ReuseAlgoConfig):
            raise TypeError("reuse_algo values must be ReuseAlgoConfig")
