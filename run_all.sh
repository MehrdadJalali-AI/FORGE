#!/usr/bin/env bash
# Full run. Safe to restart: finished stages are skipped and LLM answers are cached.
#   GPU=0 PORT=8123 bash run_all.sh            (add  nohup ... &  or use tmux / run_all.sbatch)
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
CFG=${CFG:-config/main.yaml}; PORT=${PORT:-8123}; MEM=${MEM:-0.88}; CTX=${CTX:-4096}
JOBS=${JOBS:-5}; CORES=$(nproc 2>/dev/null || echo 8)
OUT=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['results'])"); mkdir -p "$OUT/done" "$OUT/logs"
AUTHOR=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['llm']['author'])")
SYSTEMS=$(python -c "import yaml;print(' '.join(yaml.safe_load(open('$CFG'))['llm']['systems']))")
VPID=""
stop() { if [ -n "$VPID" ]; then kill "$VPID" 2>/dev/null || true; wait "$VPID" 2>/dev/null || true; VPID=""; fi; }
trap stop EXIT
stage() { local n=$1; shift
  if [ -e "$OUT/done/$n" ]; then echo "[skip] $n"; return; fi
  echo "[run ] $n  $(date '+%F %T')"
  if python -m forge3.run --config "$CFG" "$@" > "$OUT/logs/$n.log" 2>&1; then touch "$OUT/done/$n"
  else echo "[FAIL] $n - last lines of $OUT/logs/$n.log:"; tail -n 25 "$OUT/logs/$n.log"; return 1; fi; }
serve() { local m=$1 t=$(basename "$1")
  echo "[serve] $m"; vllm serve "$m" --port "$PORT" --host 127.0.0.1 --gpu-memory-utilization "$MEM" --max-model-len "$CTX" > "$OUT/logs/vllm_$t.log" 2>&1 & VPID=$!
  export FORGE_LLM_URL="http://127.0.0.1:$PORT/v1"
  for _ in $(seq 1 360); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && return 0
    kill -0 "$VPID" 2>/dev/null || { echo "[FAIL] vLLM stopped for $m"; tail -n 25 "$OUT/logs/vllm_$t.log"; VPID=""; return 1; }
    sleep 5; done
  echo "[FAIL] vLLM not ready after 30 min for $m"; return 1; }

stage prepare prepare; stage hnsw hnsw; stage benchmark benchmark
FIELDS="OMS metals PLD ASA VF"
# embeddings are computed one field at a time on the GPU, scoring runs in parallel on the CPU
export OMP_NUM_THREADS=$(( CORES / JOBS > 0 ? CORES / JOBS : 1 )); pids=()
for f in $FIELDS; do stage "missing-$f" missing --field "$f" & pids+=($!); while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done; done
for p in "${pids[@]}"; do wait "$p"; done
stage external external
if [ ! -e "$OUT/done/author" ]; then serve "$AUTHOR"; stage author author; stop; fi
stage parse-rules parse-rules; stage claims-rules claims-rules
for m in $SYSTEMS; do t=$(basename "$m")
  if [ ! -e "$OUT/done/parse-$t" ] || [ ! -e "$OUT/done/claims-$t" ]; then
    serve "$m"; stage "parse-$t" parse-llm --model "$m"; stage "claims-$t" claims-llm --model "$m"; stop; fi
done
if [ ! -e "$OUT/done/audit" ]; then serve "$AUTHOR"; stage audit audit; stop; fi
stage retrieve retrieve
rm -f "$OUT/done/report"; stage report report
{ date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || true; python -V; pip freeze || true; } > "$OUT/environment.txt" 2>&1
Z="FORGE_results_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "$Z" --exclude="$OUT/embeddings/*.npy" "$OUT" $([ -d manuscript ] && echo manuscript)
echo "DONE. Results: $Z"
