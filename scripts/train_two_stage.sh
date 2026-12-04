#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

for output in runs/f3_semantic_stage1 runs/f3_instruction_stage2; do
  if [[ -e "$output" ]]; then
    printf 'Refusing to overwrite existing output directory: %s\n' "$output" >&2
    exit 1
  fi
done

.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli semantic-adapt \
  --distributed --data-root /workspace/datasets \
  --annotations /workspace/datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl test.jsonl \
  --imagenet-synsets /workspace/datasets/imagenet_synsets.txt \
  --imagenet-synset-names /workspace/datasets/imagenet_synset_to_lemma.txt \
  --train-limit 84652 --validation-limit 1000 \
  --epochs 30 --freeze-f3-epochs 4 \
  --learning-rate 1e-4 --f3-learning-rate 1e-5 \
  --micro-batch-size 4 --gradient-accumulation-steps 32 \
  --save-every-epoch --visualize-every-epoch --visualization-examples 3 \
  --output-dir runs/f3_semantic_stage1

for file in config.json adapter.pt f3.pt; do
  if [[ ! -f "runs/f3_semantic_stage1/$file" ]]; then
    printf 'Stage 1 did not save its best checkpoint: missing %s\n' "$file" >&2
    exit 1
  fi
done

.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli train \
  --distributed --data-root /workspace/datasets \
  --annotations /workspace/datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl test.jsonl --train-limit 50000 --validation-limit 1000 \
  --epochs 15 --init-checkpoint runs/f3_semantic_stage1 \
  --finetune-f3 --freeze-f3-epochs 3 --f3-learning-rate 1e-6 \
  --micro-batch-size 2 --gradient-accumulation-steps 32 \
  --grounding-loss-weight 0.2 --event-class-loss-weight 0.5 \
  --save-every-epoch --visualize-every-epoch --visualization-examples 3 \
  --output-dir runs/f3_instruction_stage2
