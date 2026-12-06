#!/usr/bin/env bash
# Score test predictions with Gemini, writing <run>/gemini_hydrogen_scores/ like earlier runs.
# Usage: GOOGLE_API_KEY=... bash scripts/score_test_runs.sh runs/<name>_epochNN_test_DATE [...]
# Runs that already have score_metrics.json are skipped. Set SCORER_MODEL to override the model.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
model="${SCORER_MODEL:-gemini-4-hydrogen}"
base_url=https://generativelanguage.googleapis.com/v1beta/openai

if (( $# == 0 )); then
  printf 'Usage: %s <run-directory> [...]\n' "$0" >&2
  exit 2
fi
if [[ -z ${GOOGLE_API_KEY:-} && -z ${GEMINI_API_KEY:-} ]]; then
  printf 'Export GOOGLE_API_KEY or GEMINI_API_KEY before running this script.\n' >&2
  exit 1
fi
for run in "$@"; do
  if [[ ! -f $run/predictions.jsonl ]]; then
    printf 'Missing predictions: %s/predictions.jsonl\n' "$run" >&2
    exit 1
  fi
done

for run in "$@"; do
  output="$run/gemini_hydrogen_scores"
  if [[ -f $output/score_metrics.json ]]; then
    printf 'Skipping %s (already scored)\n' "$run"
    continue
  fi
  printf '=== %s ===\n' "$run"
  rm -rf "$output"
  .venv/bin/python -m event_llm.score_predictions --input "$run/predictions.jsonl" \
    --output-dir "$output" --model "$model" --base-url "$base_url"
done

.venv/bin/python - "$@" <<'PY'
import json
import sys
from pathlib import Path

print(f"\n{'run':<60} {'mean':>5} {'object':>7} {'action':>7} {'scene':>7}")
for run in sys.argv[1:]:
    metrics = json.loads((Path(run) / "gemini_hydrogen_scores" / "score_metrics.json").read_text())
    categories = metrics["categories"]
    scores = [categories[name]["mean_llm_score"] for name in
              ("object_recognition", "action_interpretation", "scene_relationships")]
    print(f"{Path(run).name:<60} {metrics['mean_llm_score']:>5.2f} " + " ".join(f"{s:>7.2f}" for s in scores))
PY
