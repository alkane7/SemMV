# SemMV: Materialized Views for Semantic Query Processing over Evolving Data

This repository contains the source code of SemMV, the benchmark used in its evaluation, and the scripts and input
data of the end-to-end experiment.

Semantic query processing extends databases with semantic predicates evaluated by large language models (LLMs), and
LLM inference dominates the cost of such queries. SemMV reduces this cost by reusing the results of earlier queries
through materialized views, and it keeps the views up to date while the underlying tables change. It has four
components:

- **Validator.** For each semantic filter of a new query, the validator finds the stored views whose results can be
  reused. Candidates pass a structural match and an embedding filter; an LLM then judges the relation between the
  query predicate and the view predicate (equivalent, subset, superset, exclusive or independent), and a
  counterexample check rejects relations that a generated record refutes.
- **Query rewriter.** Validated relations become alternative plans in the cost-based optimizer. An equivalent view
  answers the filter from its stored decisions; a subset, superset or exclusive view decides part of the rows and
  leaves the rest undecided.
- **Two-sided scan algorithm.** The undecided rows are ranked by a local reranker, and only the uncertain middle of
  the ranking is sent to the LLM. The scan stops when the estimated precision and recall reach the specified target.
- **Maintenance manager.** Insertions, updates and deletions on the source tables are propagated to the views by a
  background worker under a lazy, eager or history-based policy. The history-based policy refreshes a view when the
  expected savings from its reuse outweigh the refresh cost; until the first workload window has completed, it
  refreshes after every change.

<p align="center">
  <img src="docs/architecture.png" alt="Architecture of SemMV" width="560">
</p>
<p align="center">
  Architecture of SemMV: validator (1), query rewriter (2), two-sided scan algorithm (3) and maintenance manager (4).
</p>

SemMV is built on the [Palimpzest](https://github.com/mitdbg/palimpzest) query engine. The Palimpzest code in this
repository is released under the MIT License of its authors (see [`src/palimpzest/LICENSE`](src/palimpzest/LICENSE));
that license applies to Palimpzest only.

## Repository layout

| Path | Content |
|---|---|
| `src/palimpzest/semmv/` | SemMV. [`src/README.md`](src/README.md) describes its modules. |
| `src/palimpzest/` (everything else) | The Palimpzest query engine, with the hooks that call SemMV. |
| `benchmark/` | The benchmark: five tables and ten workload traces. See [`benchmark/README.md`](benchmark/README.md). |
| `experiments/e2e/` | An end-to-end example: one benchmark trace replayed through SemMV. See [Example](#example). |
| `environment/` | Frozen package versions of the experiment environments. |
| `docs/` | The architecture figure shown above. |

## Requirements

Software:

- Python 3.12 or later, on Linux with CUDA.
- An OpenAI-compatible LLM endpoint that serves the model used for semantic filters, relation judgments and row
  judgments. The defaults assume Llama-3.3-70B served by a local [vLLM](https://github.com/vllm-project/vllm) server
  at `http://127.0.0.1:8000/v1` under the name `llama-3.3-70b`.
- Two local models, downloaded from the Hugging Face hub on first use: `BAAI/bge-large-en-v1.5` (embedding filter)
  and `Qwen/Qwen3-Reranker-4B` (ranking of undecided rows).

Hardware. The experiments ran on one machine with four NVIDIA H100 GPUs (80 GB each), which held all three models:
the LLM on the four GPUs with tensor parallelism, the embedding model on one of them, and the reranker on two of
them, scoring in parallel. Other configurations were not tested.

## Installation

```bash
git clone https://github.com/alkane7/SemMV.git
cd SemMV
pip install .
```

The installed distribution is named `semmv` and provides the `palimpzest` Python package, which is the modified
engine. It should therefore not be installed in the same environment as the upstream `palimpzest` distribution.

`pip install .` resolves the dependency ranges in `pyproject.toml`. The exact package versions of the experiments are
frozen in [`environment/`](environment/): `requirements-semmv.txt` for the SemMV process and `requirements-vllm.txt` for
the vLLM server, which runs in a separate environment. To reproduce the SemMV environment (its `torch` is a CUDA
build, which comes from the PyTorch package index):

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r environment/requirements-semmv.txt
pip install --no-deps .
```

To serve the LLM locally, install vLLM in its own environment (`pip install -r environment/requirements-vllm.txt`)
and start a server, for example:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve meta-llama/Llama-3.3-70B-Instruct --served-model-name llama-3.3-70b \
    --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.55 \
    --enable-prefix-caching --seed 0 --port 8000
```

This is the server configuration of the experiments; `--gpu-memory-utilization 0.55` leaves room for the two local
models on the same GPUs. `VLLM_SERVER_DEV_MODE=1` enables the endpoint that resets the prefix cache,
which the example below calls before every replay.

## Example

`experiments/e2e/` replays the Execution stage of benchmark trace A2 (Progressive Drill-Down) through SemMV under the
history-based maintenance policy, and records every query and mutation:

```bash
cd experiments/e2e
bash run_e2e.sh
```

[`experiments/e2e/README.md`](experiments/e2e/README.md) describes the settings, the input data and the output.

## Configuration

The settings of validation and reuse at query time are fields of `SemMVConfig`, documented with their defaults in
[`src/palimpzest/semmv/config.py`](src/palimpzest/semmv/config.py). The maintenance policy and the workload windows
are arguments of `MaterializedViewPipeline` (`src/palimpzest/semmv/mv/pipeline.py`).

## Benchmark

`benchmark/` contains five tables drawn from Amazon Reviews, PubMed and Stack Exchange, and ten workload traces of
queries and mutations over them. [`benchmark/README.md`](benchmark/README.md) and
[`benchmark/trace/README.md`](benchmark/trace/README.md) describe the files and the replay protocol.
