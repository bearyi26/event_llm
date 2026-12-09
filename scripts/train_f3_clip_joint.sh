#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

output=runs/f3_clip_instruction_joint_block32_global
if [[ -e "$output" ]]; then
  printf 'Refusing to overwrite existing output directory: %s\n' "$output" >&2
  exit 1
fi

.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli train \
  --distributed --backend f3-clip --mode joint --diffusion-training-block-size 32 \
  --joint-diffusion-weight 0.3 --joint-ar-warmup-epochs 1 \
  --data-root /workspace/datasets \
  --annotations /workspace/datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl test.jsonl \
  --train-limit 84652 --validation-limit 1000 --epochs 20 \
  --micro-batch-size 4 --gradient-accumulation-steps 32 \
  --grounding-loss-weight 0 --event-class-loss-weight 0.3 --resampler-cls-token \
  --lr-schedule cosine --warmup-ratio 0.05 --min-lr-ratio 0.1 \
  --data-workers 4 --precompute-clip-cache \
  --save-every-epoch --visualize-every-epoch --visualization-examples 3 \
  --output-dir "$output"
