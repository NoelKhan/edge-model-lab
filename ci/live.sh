#!/usr/bin/env bash
# Live stage: smoke-bench a real Ollama model. Skips (exit 0, "SKIP:" line) when Ollama or the model is missing.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
OUT="${1:-.data/ci/live}"
PY="${EML_PY:-.venv/bin/python}"
MODEL="${EML_LIVE_MODEL:-mistral:7b-instruct}"
export PYTHONPATH="$PWD/src" EML_DATA_DIR="$OUT/data" PYTHONPYCACHEPREFIX="$PWD/.data/pycache"
state=$("$PY" - "$MODEL" <<'PY'
import sys
from edge_model_lab.ollama import Client
c = Client()
if not c.available():
    print("down")
else:
    names = c.tags()
    m = sys.argv[1]
    print("ok" if m in names or m + ":latest" in names else "missing")
PY
)
case "$state" in
  down) echo "SKIP: Ollama is not running at 127.0.0.1:11434"; exit 0 ;;
  missing) echo "SKIP: $MODEL is not installed in Ollama (set EML_LIVE_MODEL)"; exit 0 ;;
esac
EML_LIVE=1 EML_LIVE_MODEL="$MODEL" "$PY" -m pytest -q -p no:cacheprovider tests/test_live.py || exit 1
bin/bench run --model "$MODEL" --suite suites/smoke.json || exit 1
bin/bench leaderboard
