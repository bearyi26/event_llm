#!/usr/bin/env bash
# Wait until GPUs 0 and 1 are idle, then start a two-GPU training launcher.
# Usage: bash scripts/wait_gpu_train.sh <clip|f3|f3_clip|event_clip>
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
  clip | f3 | f3_clip | event_clip) launcher="scripts/train_$1.sh" ;;
  *)
    printf 'Usage: %s <clip|f3|f3_clip|event_clip>\n' "$0" >&2
    exit 2
    ;;
esac
if [[ ! -f $launcher ]]; then
  printf 'Missing launcher: %s\n' "$launcher" >&2
  exit 1
fi

threshold_mib="${GPU_FREE_THRESHOLD_MIB:-512}"
interval_s="${GPU_POLL_SECONDS:-60}"
if [[ ! $threshold_mib =~ ^[0-9]+$ || ! $interval_s =~ ^[1-9][0-9]*$ ]]; then
  printf 'GPU_FREE_THRESHOLD_MIB and GPU_POLL_SECONDS must be a non-negative and a positive integer, respectively.\n' >&2
  exit 1
fi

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
    if (( used > threshold_mib )); then
      ready=false
    fi
    printf '[%s] GPU %s: %s MiB used\n' "$(date '+%F %T')" "$gpu" "$used"
  done
  if [[ $ready == true ]]; then
    printf 'Both GPUs are available; starting %s.\n' "$launcher"
    exec bash "$launcher"
  fi
  printf 'Waiting %s seconds before checking again.\n' "$interval_s"
  sleep "$interval_s"
done
