# Predictive Event Features for Event-Language Understanding

This repository implements the primary experiment from the proposal: a frozen
Fast Feature Field (F3) event encoder and a frozen Nemotron-Labs-Diffusion 3B
language model connected by a trainable event adapter. Training uses
autoregressive next-token cross-entropy. The EventGPT/CLIP and voxel-CNN
baselines, and diffusion-mode adaptation, are intentionally deferred.

## Requirements

- Python 3.11
- NVIDIA GPU with BF16 support recommended; the 3B model fits on one 24 GB GPU
  for the default adapter training settings.
- EventGPT dataset access accepted on Hugging Face, with the dataset downloaded
  locally. The released dataset is about 107 GB.
- Hugging Face access to `nvidia/Nemotron-Labs-Diffusion-3B` and acceptance of
  its model license.

Activate the `event_llm` Conda environment. For the reported RTX 4090 driver,
install a CUDA-enabled PyTorch wheel, then install this project:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[dev]"
```

The F3 checkpoint is downloaded by PyTorch Hub on the first run. Nemotron
weights and tokenizer are downloaded from Hugging Face on first training or
evaluation. No credentials are stored by this project.

## Data

The default layout matches the released EventGPT dataset:

```text
datasets/
  EventGPT_Instruction_Subset.json
  event_npy/
    <sequence-or-class>/<event-file>.npy
```

Each annotation row has `id`, `event_data`, and a two-turn `conversations`
list. Event files are NumPy object arrays containing numeric `x`, `y`, `t`,
and `p` arrays. The loader follows EventGPT's spatial convention
(`max(x) + 1`, `max(y) + 1`) and creates successive 20 ms windows. F3 receives
normalized `(x, y, t, p)` event coordinates. Because EventGPT's files use NumPy
object arrays, they require pickle loading; only use files from the trusted
dataset source.

Check download completeness:

```bash
event-llm validate-data --data-root datasets
event-llm validate-data --data-root datasets --require-complete
```

The first command reports the number of available and missing event files,
which is useful while a download is in progress. Training fails explicitly if
the requested sample counts cannot be made from available files.

## Manually checked test set

The annotation release does not provide the proposal's 100 manually checked
questions or their evaluation categories. Generate a CSV of 100 distinct
event streams, then manually review it:

```bash
event-llm prepare-review --data-root datasets --count 100 --output data/test_review.csv
```

For each retained row, set `keep` to `yes` and set `category` to exactly one of:

- `object_recognition`
- `action_interpretation`
- `scene_relationships`

Set `keep` to `no` for a question that should not be in the test set. Ensure
exactly 100 rows remain accepted, then import:

```bash
event-llm import-review \
  --data-root datasets \
  --input data/test_review.csv \
  --output data/test.jsonl
```

The importer rejects missing/invalid categories, missing event files,
duplicate IDs, and a final accepted count other than 100. Keep this test file
fixed for all model comparisons.

## Train the F3 adapter

```bash
event-llm train \
  --data-root datasets \
  --annotations datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl data/test.jsonl \
  --train-limit 20000 \
  --output-dir runs/f3_nemotron
```

The default split is by event file: test event streams are excluded from both
training and validation, and validation event files are disjoint from training
event files. Only the adapter is optimized; F3 and Nemotron remain frozen.
F3 features are cached under `cache/f3` for reuse across epochs and
training-size experiments. To bypass that cache, pass `--no-feature-cache`.
Use smaller `--train-limit` and `--validation-limit` values for a smoke run
while the full dataset is downloading.

The adapter reduces F3 maps to 8-by-8 spatial tokens per 20 ms window, applies
a small temporal Transformer, then projects the result into Nemotron's token
embedding space. Its checkpoint and experiment settings are saved in the
output directory.

## Evaluate

Generate outputs and report event-processing and answer-generation latency:

```bash
event-llm evaluate \
  --data-root datasets \
  --test-jsonl data/test.jsonl \
  --checkpoint runs/f3_nemotron \
  --output-dir runs/f3_nemotron/evaluation
```

Evaluation bypasses the feature cache by default so event-processing latency
includes loading and extracting F3 features for each example. It writes
`predictions.jsonl` and `metrics.json`, with latency summarized overall and by
category.

To add the proposal's 1-to-5 LLM scoring, configure an OpenAI-compatible
endpoint and select its exact model ID through environment variables. Gemini
models can be used through Google's OpenAI-compatible endpoint:

```bash
export OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export GEMINI_API_KEY=...
export EVENT_LLM_SCORER_MODEL=<available-model-id>
event-llm evaluate --score
```

Alternatively, `OPENAI_API_KEY` and `EVENT_LLM_SCORER_MODEL` use the default
OpenAI endpoint. The API key is read from the environment, never saved in
files, and should not be passed on the command line. The selected evaluator
model and endpoint are not hard-coded because the proposal does not specify a
Gemini model version.

## Main commands

```text
event-llm validate-data
event-llm prepare-review
event-llm import-review
event-llm train
event-llm evaluate
```

Run focused tests with `pytest`.

