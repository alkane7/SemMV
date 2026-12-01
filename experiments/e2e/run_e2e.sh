#!/usr/bin/env bash
# Replay the Execution stage of benchmark trace A2 through SemMV under the history-based maintenance strategy, from
# the saved state in inputs/. README.md lists the settings; the defaults are those of the experiments (four GPUs);
# adapt EMBEDDING_DEVICE, RERANKER_DEVICES, BASE_URL and MODEL to your machine.
#
#   bash run_e2e.sh

set -uo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)

RUN=${RUN:-run1}
STRATEGIES=${STRATEGIES:-history}
POLICY=${POLICY:-mintime}
PYTHON=${PYTHON:-python}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
RUN_DIR=$HERE/runs/$RUN

export TMPDIR=$RUN_DIR/_state
mkdir -p "$RUN_DIR/_state" "$HERE/logs"
LOG=$HERE/logs/$RUN-$(date +%Y%m%d-%H%M%S).log

ARGS=(--llm vllm --base-url "$BASE_URL" --model-id "${MODEL:-llama-3.3-70b}"
      --benchmark-root "${BENCHMARK_ROOT:-$HERE/../../benchmark}" --traces-dir trace --traces A2 --start execution
      --mv-dir "$HERE/inputs/mv_store" --history-dir "$HERE/inputs/history_store"
      --reuse validation --partial-reuse-method algo
      --strategies "$STRATEGIES" --policy "$POLICY"
      --arrivals offsets --time-scale 1
      --max-workers 32 --max-tokens 1024 --reasoning-effort disable
      --workload-window-size 2 --workload-history-windows 5
      --embedding-device "${EMBEDDING_DEVICE:-cuda:1}"
      --reranker-devices "${RERANKER_DEVICES:-cuda:2,cuda:3}" --reranker-token-budget 20000
      --run-dir "$RUN_DIR" --skip-existing)
[[ -n "${EMBEDDING_MODEL:-}" ]] && ARGS+=(--embedding-model "$EMBEDDING_MODEL")
[[ -n "${RERANKER_CACHE_DIR:-}" ]] && ARGS+=(--reranker-cache-dir "$RERANKER_CACHE_DIR")
[[ "${RESET_PREFIX_CACHE:-1}" == 1 ]] && ARGS+=(--reset-prefix-cache)

{
  echo "[$(date '+%F %T')] run $RUN: $PYTHON trace_runner.py ${ARGS[*]}"
  echo "[$(date '+%F %T')] LLM server requests running / waiting before the start:"
  curl -s -m 10 "${BASE_URL%/v1}/metrics" | grep -E '^vllm:num_requests_(running|waiting)' || echo "  (metrics unavailable)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
} | tee "$LOG"

"$PYTHON" trace_runner.py "${ARGS[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
echo "[$(date '+%F %T')] finished with exit status $status" | tee -a "$LOG"
exit "$status"
