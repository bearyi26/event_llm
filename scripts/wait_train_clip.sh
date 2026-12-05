#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ ${CUDA_VISIBLE_DEVICES+x} && $CUDA_VISIBLE_DEVICES != 0,1 ]]; then
  printf 'This launcher checks GPUs 0 and 1; unset CUDA_VISIBLE_DEVICES or set it to 0,1.\n' >&2
  exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1

while true; do
  ready=true
  for gpu in 0 1; do
    if ! memory=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits); then
      printf 'Failed to query GPU %s memory with nvidia-smi.\n' "$gpu" >&2
      exit 1
    fi
    if [[ ! $memory =~ ^[[:space:]]*([0-9]+)[[:space:]]*$ ]]; then
      printf 'Invalid GPU %s memory reading: %s\n' "$gpu" "$memory" >&2
      exit 1
    fi
    used=$((10#${BASH_REMATCH[1]}))
    if (( used > 512 )); then
      ready=false
    fi
    printf 'GPU %s: %s MiB used\n' "$gpu" "$used"
  done
  if [[ $ready == true ]]; then
    printf 'Both GPUs are available; starting CLIP training.\n'
    exec bash scripts/train_clip.sh
  fi
  printf 'Waiting 60 seconds before checking again.\n'
  sleep 60
done
