#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

run="${1:-runs/f3_clip_instruction_diffusion}"
output="${2:-${run}/test_loss_le_1.25}"
gpu="${GPU_ID:-0}"
threshold="${GPU_FREE_THRESHOLD_MIB:-512}"
interval="${GPU_POLL_SECONDS:-60}"
if (( $# > 2 )); then
  printf 'Usage: %s [training-run] [new-output-directory]\n' "$0" >&2
  exit 2
fi
if [[ ! $gpu =~ ^[0-9]+$ || ! $threshold =~ ^(0|[1-9][0-9]*)$ || ! $interval =~ ^[1-9][0-9]*$ ]]; then
  printf 'GPU_ID, GPU_FREE_THRESHOLD_MIB and GPU_POLL_SECONDS must be valid integers.\n' >&2
  exit 1
fi
if [[ ${CUDA_VISIBLE_DEVICES+x} && $CUDA_VISIBLE_DEVICES != "$gpu" ]]; then
  printf 'Unset CUDA_VISIBLE_DEVICES or set it to GPU_ID (%s).\n' "$gpu" >&2
  exit 1
fi
if [[ -z ${GOOGLE_API_KEY:-} && -z ${GEMINI_API_KEY:-} ]]; then
  printf 'Export GOOGLE_API_KEY or GEMINI_API_KEY before starting this script.\n' >&2
  exit 1
fi
if [[ ! -d $run/checkpoints || -e $output ]]; then
  printf 'Expected %s/checkpoints and a NEW output directory: %s\n' "$run" "$output" >&2
  exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"

while true; do
  if ! memory=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits); then
    printf 'Failed to query GPU %s.\n' "$gpu" >&2
    exit 1
  fi
  if [[ ! $memory =~ ^[[:space:]]*([0-9]+)[[:space:]]*$ ]]; then
    printf 'Invalid GPU memory reading: %s\n' "$memory" >&2
    exit 1
  fi
  used=$((10#${BASH_REMATCH[1]}))
  printf 'GPU %s: %s MiB used (threshold %s MiB).\n' "$gpu" "$used" "$threshold"
  if (( used <= threshold )); then
    break
  fi
  sleep "$interval"
done

# Select after waiting so checkpoints saved while training finishes are included.
selected=$(.venv/bin/python - "$run" <<'PY'
import json
import math
import sys
from pathlib import Path

selected = []
for checkpoint in sorted((Path(sys.argv[1]) / "checkpoints").glob("epoch_*")):
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("mode") != "diffusion":
        continue
    loss = config.get("validation_loss")
    if not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise ValueError(f"Missing or invalid validation loss: {checkpoint}")
    if loss <= 1.25:
        if not (checkpoint / "adapter.pt").is_file():
            raise FileNotFoundError(checkpoint / "adapter.pt")
        selected.append(str(checkpoint))
        print(f"Selected {checkpoint.name}: validation loss {loss:.6f}", file=sys.stderr)
if not selected:
    raise ValueError("No diffusion checkpoints have validation loss <= 1.25")
print("\n".join(selected))
PY
)
mapfile -t checkpoints <<< "$selected"
mkdir -p "$output"
printf 'Testing %s checkpoints on 100 examples each; Gemini API charges may apply.\n' "${#checkpoints[@]}"
for checkpoint in "${checkpoints[@]}"; do
  destination="$output/$(basename "$checkpoint")"
  .venv/bin/python -u -m event_llm.cli evaluate \
    --data-root /workspace/datasets --test-jsonl test.jsonl --test-count 100 \
    --checkpoint "$checkpoint" --output-dir "$destination" --device cuda:0 \
    --max-new-tokens 128 --diffusion-block-size 32 --diffusion-steps 32 \
    --diffusion-confidence-threshold 0.9
  .venv/bin/python -u -m event_llm.score_predictions \
    --input "$destination/predictions.jsonl" \
    --output-dir "$destination/gemini_hydrogen_scores" \
    --model gemini-4-hydrogen \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai
done
