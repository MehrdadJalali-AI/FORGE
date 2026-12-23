#!/usr/bin/env bash
# Development side: builds ../../FORGE_confirm.zip from the current checker code and the frozen inputs.
set -euo pipefail
cd "$(dirname "$0")"; T=$(mktemp -d); D="$T/FORGE_confirm"; mkdir -p "$D/src/forge3"
cp -R inputs PROTOCOL.md README.md confirm.yaml run_confirm.sh "$D/"
for f in __init__ confirm claims benchmark data dsl llm stats parsing; do [ -f "../src/forge3/$f.py" ] && cp "../src/forge3/$f.py" "$D/src/forge3/"; done
OUT="$(cd ../.. && pwd)/FORGE_confirm.zip"; rm -f "$OUT"; (cd "$T" && zip -qrX "$OUT" FORGE_confirm -x '*.DS_Store'); echo "$OUT"
