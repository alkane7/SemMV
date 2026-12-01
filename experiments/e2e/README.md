# End-to-end example

This folder replays one benchmark trace through SemMV: the Execution stage of trace A2 (Progressive Drill-Down,
7 queries and 4 mutations on 6 preset views), under the history-based maintenance policy.

## Running

Install SemMV and start the LLM server (see the repository README). Then, from this folder:

```bash
bash run_e2e.sh                                   # into runs/run1
STRATEGIES=lazy,eager,history bash run_e2e.sh     # all three maintenance policies, one replay after another
```

The defaults are the settings of the experiments, which ran on four GPUs shared with the LLM server (see the
repository README): the embedding model on `cuda:1` and the reranker on `cuda:2` and `cuda:3`. Set the variables below
to match your machine before running, in particular `EMBEDDING_DEVICE`, `RERANKER_DEVICES`, `BASE_URL` and `MODEL`.

Events arrive at the times recorded in the trace, so a replay takes about 10 minutes. Re-running the same command
continues a run: finished replays are skipped.

The settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `RUN` | `run1` | Name of the run; results go to `runs/<RUN>/`, the log to `logs/`. |
| `STRATEGIES` | `history` | Maintenance policies to replay, comma-separated: `lazy`, `eager`, `history`. |
| `BASE_URL`, `MODEL` | `http://127.0.0.1:8000/v1`, `llama-3.3-70b` | OpenAI-compatible LLM server and the name of the served model. |
| `EMBEDDING_MODEL`, `EMBEDDING_DEVICE` | `BAAI/bge-large-en-v1.5`, `cuda:1` | Embedding model of the validator (id or local path) and its device. |
| `RERANKER_DEVICES` | `cuda:2,cuda:3` | Devices of the reranker, comma-separated; several devices score in parallel. |
| `RERANKER_CACHE_DIR` | Hugging Face default | Cache directory that holds the reranker. |
| `RESET_PREFIX_CACHE` | `1` | Resets the prefix cache of the vLLM server before every replay, which needs a server started with `VLLM_SERVER_DEV_MODE=1`; set to `0` otherwise. |
| `POLICY`, `BENCHMARK_ROOT`, `PYTHON` | `mintime`, `../../benchmark`, `python` | Optimizer policy, benchmark folder and Python interpreter. |

## Files

| File | Content |
|---|---|
| `run_e2e.sh` | Starts the replays with the settings of the experiment. |
| `trace_runner.py` | The replay: loads the trace and its views, sends every event at its scheduled arrival time, and writes the results. |
| `benchmark.py` | Reads the benchmark (`benchmark/`) and compiles trace queries into Palimpzest plans. |
| `profiling.py` | Per-event recording: timing of every stage, every LLM call, the executed plan and the result. |
| `activity.py` | Busy and idle time of a replay, computed from the recorded files. |
| `inputs/` | The state every replay starts from. |

## Input data

- `inputs/mv_store/vllm/trace/A2/run0/execution/<view>.json`: the six preset views of the trace at the start of the
  Execution stage. A file holds the predicate, the table and the prompt settings of the view, the token usage of its
  construction, and the decision of the view's filter for every source row, as judged by Llama-3.3-70B.
- `inputs/history_store/vllm/trace/A2/history.json`: the workload statistics of the History stage that the
  history-based policy reads: per view and workload window, the reuses, updates and maintenance runs with their
  costs. They were collected by replaying the History stage with eager maintenance; the cost of a partial reuse is
  the estimated cost of the two-sided scan algorithm.

The views and the statistics were produced with the settings of `run_e2e.sh` and are meant to be used with them.
The runner checks part of this when it loads them: the output token limit and the prompt setting of the views, and
for the statistics also the reuse method, the workload window settings and the token prices. It does not check the
model, so a different model must not be combined with these files.

## Output

`runs/<run>/` contains `summary.csv` (one row per policy), `manifest.json` (settings and code revision),
`A2/<policy>.json` (all queries, maintenance events and decisions of one replay) and
`A2/<policy>/nodes/<NNN>_<event id>_<type>/` (one folder per trace event; `profiling.py` describes its files).
`logs/` holds one log per invocation of `run_e2e.sh`.
