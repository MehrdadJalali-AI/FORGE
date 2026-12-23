#!/usr/bin/env bash
# Confirmation run.  bash run_confirm.sh      Safe to restart: finished stages are skipped, model answers are cached.
#   optional: GPU=0 PORT=8133 MEM=0.88 FORGE_ENV=/path/to/.venv
set -euo pipefail
cd "$(dirname "$0")"
FOUND=""
for e in "${FORGE_ENV:-}" .venv ../.venv ../FORGE_v3/.venv ../../FORGE_v3/.venv; do
  if [ -n "$e" ] && [ -f "$e/bin/activate" ]; then source "$e/bin/activate"; FOUND=$e; break; fi; done
echo "[env ] ${FOUND:-current shell}"
command -v vllm >/dev/null || { echo "vllm not found. Set the environment of the first run:  FORGE_ENV=/path/to/FORGE_v3/.venv bash run_confirm.sh"; exit 1; }
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
CFG=${CFG:-confirm.yaml}; PORT=${PORT:-8133}; MEM=${MEM:-0.88}; CTX=${CTX:-4096}
get() { python -c "import yaml;c=yaml.safe_load(open('$CFG'));v=c['$1'];print(' '.join(v) if isinstance(v,list) else v)"; }
OUT=$(get results); AUTHOR=$(get author); SYSTEMS=$(get systems); mkdir -p "$OUT/done" "$OUT/logs"
VPID=""
stop() { if [ -n "$VPID" ]; then kill "$VPID" 2>/dev/null || true; wait "$VPID" 2>/dev/null || true; VPID=""; fi; }
trap stop EXIT
stage() { local n=$1; shift
  if [ -e "$OUT/done/$n" ]; then echo "[skip] $n"; return; fi
  echo "[run ] $n  $(date '+%F %T')"
  if python -m forge3.confirm --config "$CFG" "$@" > "$OUT/logs/$n.log" 2>&1; then touch "$OUT/done/$n"
  else echo "[FAIL] $n - last lines of $OUT/logs/$n.log:"; tail -n 25 "$OUT/logs/$n.log"; exit 1; fi; }
serve() { local m=$1 t; t=$(basename "$1")
  if curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health"; then echo "[FAIL] port $PORT is already in use. Choose another one:  PORT=8140 bash run_confirm.sh"; exit 1; fi
  echo "[serve] $m"; vllm serve "$m" --port "$PORT" --host 127.0.0.1 --gpu-memory-utilization "$MEM" --max-model-len "$CTX" > "$OUT/logs/vllm_$t.log" 2>&1 & VPID=$!
  export FORGE_LLM_URL="http://127.0.0.1:$PORT/v1"
  for _ in $(seq 1 900); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && return 0
    kill -0 "$VPID" 2>/dev/null || { echo "[FAIL] vLLM stopped for $m"; tail -n 25 "$OUT/logs/vllm_$t.log"; VPID=""; exit 1; }
    sleep 2; done
  echo "[FAIL] vLLM not ready after 30 min for $m"; exit 1; }

if [ ! -e "$OUT/done/author" ]; then serve "$AUTHOR"; stage author author; stop; fi
for m in $SYSTEMS; do t=$(basename "$m")
  if [ ! -e "$OUT/done/check-$t" ]; then serve "$m"; stage "check-$t" check --model "$m"; stop; fi; done
if [ ! -e "$OUT/done/audit" ]; then serve "$AUTHOR"; stage audit audit; stop; fi
rm -f "$OUT/done/report"; stage report report
{ date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null || true; python -V; pip freeze 2>/dev/null || true; } > "$OUT/environment.txt" 2>&1
cat "$OUT/SUMMARY.md"
Z="FORGE_confirm_results_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "$Z" --exclude="$OUT/logs/vllm_*.log" "$OUT" inputs PROTOCOL.md "$CFG"
echo "DONE. Send back: $Z"
