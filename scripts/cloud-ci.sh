#!/usr/bin/env bash
# Run edge-model-lab CI on GitHub Actions, on demand only.
# Usage: scripts/cloud-ci.sh [--ref <branch>] [--stages preflight,static,unit] [--yes]
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
REF="$(git rev-parse --abbrev-ref HEAD)"
STAGES="preflight,static,unit"
YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --yes) YES=1; shift ;;
    -h|--help) sed -n 2,3p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 64 ;;
  esac
done
WF=edge-model-lab-ci.yml
gh auth status >/dev/null 2>&1 || { echo "gh is not signed in; run: gh auth login" >&2; exit 1; }
if ! git ls-remote --exit-code --heads origin "$REF" >/dev/null 2>&1; then
  echo "branch $REF is not on origin; push it first" >&2
  exit 1
fi
echo "workflow: $WF  ref: $REF  stages: $STAGES"
echo "estimate: ~2 billed minutes on ubuntu-latest (setup-python + pytest; the live stage never runs in the cloud)"
if [ "$YES" != 1 ]; then
  read -r -p "dispatch? [y/N] " ans
  case "$ans" in y|Y|yes) ;; *) echo "cancelled"; exit 0 ;; esac
fi
gh workflow run "$WF" --ref "$REF" -f stages="$STAGES"
sleep 5
RUN_ID="$(gh run list --workflow "$WF" --branch "$REF" --limit 1 --json databaseId -q '.[0].databaseId')"
gh run watch "$RUN_ID" --exit-status || status=$?
mkdir -p .data/cloud-ci
gh run download "$RUN_ID" --dir ".data/cloud-ci/$RUN_ID" || true
echo "report: .data/cloud-ci/$RUN_ID"
exit "${status:-0}"
