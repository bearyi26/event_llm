#!/usr/bin/env bash
set -eu

if [ "$#" -gt 1 ]; then
    echo "Usage: bash score_validation_bundle.sh [new-output-directory]" >&2
    exit 2
fi

cd "$(dirname "$0")"
results=${1:-validation-results}
if [ -z "${GOOGLE_API_KEY:-}" ]; then
    echo "Export GOOGLE_API_KEY before running this script." >&2
    exit 1
fi
if [ -e "$results" ]; then
    echo "Output path already exists: $results. Choose a new output directory." >&2
    exit 1
fi
for candidate in original control aspect_polarity grounding_fixed; do
    if [ ! -f "$candidate.jsonl" ]; then
        echo "Missing input file: $candidate.jsonl" >&2
        exit 1
    fi
done
python3 -c 'import httpx' || {
    echo "Install the scorer dependency with: python3 -m pip install httpx" >&2
    exit 1
}

echo "Scoring four validation sets: 512 Google API requests; charges may apply."
mkdir "$results"
for candidate in original control aspect_polarity grounding_fixed; do
    echo "=== $candidate ==="
    python3 -m event_llm.score_predictions \
        --input "$candidate.jsonl" \
        --output-dir "$results/$candidate" \
        --model gemini-4-carbon \
        --base-url https://generativelanguage.googleapis.com/v1beta/openai
done

python3 - "$results" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("\nValidation mean scores:")
for candidate in ("original", "control", "aspect_polarity", "grounding_fixed"):
    metrics = json.loads((root / candidate / "score_metrics.json").read_text())
    print(f"{candidate}: {metrics['mean_llm_score']:.3f}/5 ({metrics['examples']} examples)")
PY
