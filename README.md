# Predictive Event Features for Event-Language Understanding

This repository implements frozen F3 and Nemotron-Labs-Diffusion 3B with a
trainable event adapter, autoregressive and masked-token diffusion adaptation,
and CLIP-style and voxel-CNN comparisons. The CLIP baseline uses EventGPT's
event-image and spatiotemporal pooling conventions, but defaults to the
original image-pretrained CLIP weights rather than EventGPT's fine-tuned
checkpoint; it is therefore not an exact reproduction of EventGPT.

## Requirements

- Python 3.11 or newer
- NVIDIA GPU with BF16 support recommended; the 3B model fits on one 24 GB GPU
  for the default adapter training settings.
- EventGPT dataset access accepted on Hugging Face, with the dataset downloaded
  locally. The released dataset is about 107 GB.
- Hugging Face access to `nvidia/Nemotron-Labs-Diffusion-3B` and acceptance of
  its model license.

Create and activate a Python environment, then install a CUDA-enabled PyTorch
wheel and this project. For the RTX 5090s on this machine, for example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev]"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The F3 checkpoint is downloaded by PyTorch Hub on the first run. Nemotron
weights and tokenizer are downloaded from Hugging Face on first training or
evaluation. Transformers is pinned to the version used for the GPU smoke test;
Nemotron's remote model code uses version-specific APIs. No credentials are
stored by this project.

## Data

The default layout matches the released EventGPT dataset:

```text
datasets/
  EventGPT_Instruction_Subset.json
  event_npy/
    <sequence-or-class>/<event-file>.npy
```

On this machine the download is in `/workspace/datasets`, not the repository's
default `datasets/` directory. The commands below use that location; adjust it
if needed:

```bash
export DATA_ROOT=/workspace/datasets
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
event-llm validate-data --data-root "$DATA_ROOT" --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json"
event-llm validate-data --data-root "$DATA_ROOT" --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json" --require-complete
```

The first command reports the number of available and missing event files,
which is useful while a download is in progress. Training fails explicitly if
the requested sample counts cannot be made from available files.

## Manually checked test set

The annotation release does not provide the proposal's 100 manually checked
questions or their evaluation categories. Generate a CSV of distinct
event streams, then manually review it:

```bash
event-llm prepare-review --data-root "$DATA_ROOT" \
  --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json" \
  --count 150 --output data/test_review.csv
```

For each retained row, set `keep` to `yes` and set `category` to exactly one of:

- `object_recognition`
- `action_interpretation`
- `scene_relationships`

To review a CSV visually, run the local browser interface:

```bash
event-llm review --data-root "$DATA_ROOT" --input data/test_candidates.csv
```

Open the printed `http://127.0.0.1:8765/` address. The left side shows an
animated sequence of 20 ms event slices and an accumulated event image; the
right side shows the question, reference answer, category, notes, and Yes/No
buttons. Red and blue represent positive and negative events, not original
image colors. Event data alone may not verify every detail in an annotation.
The category and notes are saved to the CSV when Yes or No is clicked. Progress
persists between sessions. Use `--port` to choose another local port.

The server binds only to localhost but has no user authentication, so other
users on a shared machine can access it while it is running. Stop it with
Ctrl+C. Run only one reviewer per CSV at a time. Only open trusted dataset
files: EventGPT's NumPy format uses pickle.

Set `keep` to `no` for a question that should not be in the test set. The extra
candidates allow rejections; ensure exactly 100 rows are accepted, then import:

```bash
event-llm import-review \
  --data-root "$DATA_ROOT" \
  --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json" \
  --input data/test_candidates.csv \
  --output data/test.jsonl
```

The provisional `test_candidates.csv` contains exactly 100 entries. If you
reject any, use **Add 20 replacement candidates** in the reviewer and assign
their categories before accepting them. Candidates are sampled from available
event files, so they may reflect an incomplete download; use `--annotations`
if the annotation JSON is not under the data root. Mark all unused candidates
as No before importing. If you generated
`data/test_review.csv` above, pass that path to both commands instead. For the
desired balance, verify 34 accepted examples in one category and 33 in each
of the other two; the importer checks category coverage, not these counts.

The importer rejects missing/invalid categories, missing event files,
duplicate IDs, a final accepted count other than 100, or a test set that does
not cover all three categories. Keep this test file fixed for all comparisons.
New checkpoints record its SHA-256 hash and evaluation rejects a different
test file, preventing accidental evaluation on training examples.

## Train the F3 adapter

```bash
event-llm train \
  --data-root "$DATA_ROOT" \
  --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json" \
  --test-jsonl data/test.jsonl \
  --train-limit 20000 \
  --output-dir runs/f3_nemotron
```

The default split is by event file: test event streams are excluded from both
training and validation, and validation event files are disjoint from training
event files. Only the adapter is optimized; F3 and Nemotron remain frozen.
With a fixed seed and dataset availability, training-size subsets are nested
and validation examples stay fixed across training limits. Wait for the dataset
download to finish before making final comparisons.
F3 features are cached under `cache/f3` for reuse across epochs and
training-size experiments. To bypass that cache, pass `--no-feature-cache`.
Use smaller `--train-limit` and `--validation-limit` values for a smoke run
while the full dataset is downloading.

The adapter reduces F3 maps to 8-by-8 spatial tokens per 20 ms window, applies
a small temporal Transformer, then projects the result into Nemotron's token
embedding space. Its checkpoint and experiment settings are saved in the
output directory.

For one data-parallel training run on both GPUs, use:

```bash
torchrun --standalone --nproc-per-node=2 -m event_llm.cli train \
  --distributed --data-root "$DATA_ROOT" \
  --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json" \
  --test-jsonl data/test.jsonl --train-limit 20000 \
  --micro-batch-size 2 --log-every 25 \
  --output-dir runs/f3_nemotron
```

For the frozen snapshot on this machine, run the following from the repository
root. Wait for the current training run to finish, or stop it first; an
interrupted epoch cannot be resumed. The separate output directory avoids
overwriting the current run.

```bash
cd /workspace/event_llm
.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli train \
  --distributed \
  --data-root /workspace/eventgpt_snapshot_20261129T210740Z \
  --annotations /workspace/eventgpt_snapshot_20261129T210740Z/EventGPT_Instruction_Subset.json \
  --test-jsonl /workspace/eventgpt_snapshot_20261129T210740Z/test.jsonl \
  --train-limit 20000 --validation-limit 1000 --seed 42 --epochs 3 \
  --micro-batch-size 4 --log-every 5 \
  --output-dir runs/f3_nemotron_batched_3epochs
```

In another terminal, monitor progress with:

```bash
tail -f /workspace/event_llm/runs/f3_nemotron_batched_3epochs/progress.jsonl
```

`--gradient-accumulation-steps` remains the global number of examples per
optimizer update, split across ranks; the final incomplete group is retained.
`--micro-batch-size` is the maximum examples per GPU forward pass, and defaults
to 1 to preserve existing behavior. For autoregressive training, try 2 and
increase it if memory and throughput measurements allow. With the default
global accumulation of 8 on two GPUs, the largest effective micro-batch per
GPU is 4. Larger batches can run out of memory depending on answer lengths.
Diffusion mode currently requires a micro-batch size of 1 because its attention
does not support padding correctly.

Rank 0 prints training and validation progress on the first step, every
`--log-every` optimizer updates or validation micro-batches, and at phase end,
and writes the same information to
`progress.jsonl` in the output directory. It includes examples processed,
running loss, elapsed time, an estimated remaining time for the current phase,
and rank 0's allocated and reserved GPU memory. The estimate can vary,
especially while features are first cached. `train_metrics.jsonl` contains
epoch summaries. These logs are replaced at the start of a new run; use a
different output directory for each run. Checkpoints are still saved only
after an epoch, and training cannot resume an interrupted epoch.

Alternatively, run independent training sizes on `--device cuda:0` and
`--device cuda:1` with separate output directories. Avoid overlapping GPU jobs
during latency measurements. GPU utilization depends on event loading, caching,
and generation; 100% utilization is not guaranteed. The default BF16 language
model and answer-only vocabulary projection reduce GPU memory and computation.
Training-size comparisons still need multiple completed runs and evaluations.
Epoch times include validation but exclude model initialization and the first
feature extraction used to determine the adapter dimensions.

## Baselines and diffusion

Use the same data, split seed, training budget, reviewed test set, and evaluation
settings for each comparison. Select the backend with `--backend clip` or
`--backend voxel` on either training command above, and give each run its own
`--output-dir`. Evaluate each checkpoint using the evaluation command below.

The CLIP baseline splits each event stream into five equal-event-count frames,
renders polarity in red/blue, uses frozen
`openai/clip-vit-large-patch14-336`, and trains a projector plus EventGPT-style
temporal/spatial mean aggregation. The first run downloads CLIP weights.
`--clip-model` can point to a compatible Hugging Face CLIP vision model and
processor exported from an EventGPT checkpoint; the image-pretrained default
is **not** EventGPT's event-fine-tuned encoder. The voxel baseline forms
five time bins per 20 ms window with separate polarity channels, then jointly
trains a small CNN and adapter. The frozen language model is shared.

For the secondary experiment, train a separate F3 adapter with
`--mode diffusion --output-dir runs/f3_nemotron_diffusion` and the same budget
as the autoregressive run. Evaluation detects the mode from the checkpoint;
`--diffusion-block-size` and `--diffusion-steps` control iterative masked-token
decoding. This implementation recomputes the full bidirectional context each
step; speed and quality must be measured, not assumed.

## Evaluate

Generate outputs and report event-processing and answer-generation latency:

```bash
event-llm evaluate \
  --data-root "$DATA_ROOT" \
  --test-jsonl data/test.jsonl \
  --checkpoint runs/f3_nemotron \
  --output-dir runs/f3_nemotron/evaluation
```

Evaluation bypasses the feature cache by default so event-processing latency
includes loading and extracting event features for each example, including the
voxel CNN. It writes
`predictions.jsonl` and `metrics.json`, with latency summarized overall and by
category.

To add the proposal's 1-to-5 LLM scoring with Gemini, set the API key without
putting it in your shell history:

```bash
read -rs -p "Gemini API key: " GOOGLE_API_KEY; echo
export GOOGLE_API_KEY
.venv/bin/event-llm evaluate \
  --data-root /workspace/eventgpt_snapshot_20261129T210740Z \
  --test-jsonl /workspace/eventgpt_snapshot_20261129T210740Z/test.jsonl \
  --checkpoint runs/f3_nemotron_batch16_3epochs \
  --output-dir runs/f3_nemotron_batch16_3epochs/evaluation --score
```

The default Gemini endpoint is `https://generativelanguage.googleapis.com/v1beta/openai`
and the requested model ID is `gemini-4-carbon`. Check that your Gemini API
account has access; if it uses another model ID, set
`EVENT_LLM_SCORER_MODEL` or pass `--scorer-model`. `OPENAI_BASE_URL` or
`--scorer-base-url` overrides the endpoint. On the Gemini endpoint,
`GOOGLE_API_KEY` takes precedence over `GEMINI_API_KEY`, which takes precedence
over `OPENAI_API_KEY`; for other endpoints, `OPENAI_API_KEY` takes precedence
and `GOOGLE_API_KEY` is not used. If only `OPENAI_API_KEY` is set and no
endpoint is specified, the default remains OpenAI's endpoint and an explicit
scorer model is required.

Scoring sends questions, reference answers, and predictions to the provider;
use it only when you are authorized to share that data. API keys are read from
the environment and should never be committed or shared in chat.
Each score and the running mean are printed as soon as the provider responds.
Scores are also flushed to `scores.jsonl` in the evaluation output directory,
along with each reason. If scoring fails, completed scores remain in that file,
but a new evaluation starts scoring again and replaces the file.
The scorer accepts JSON responses with or without a Markdown code fence.

### Score saved predictions on another computer

If the training server cannot reach Gemini, copy `predictions.jsonl` and the
`event_llm` files `__init__.py`, `scoring.py`, and `score_predictions.py` to
your computer. With Python 3.11 or later, from the directory containing the
`event_llm` folder and `predictions.jsonl`, run:

```bash
python -m pip install 'httpx>=0.27'
python -m event_llm.score_predictions --input predictions.jsonl \
  --output-dir scoring-results
```

Export `GOOGLE_API_KEY` in your shell first, or add `--prompt-api-key` to enter
the key privately. A Google key selects Gemini's default endpoint unless
`OPENAI_BASE_URL` or `--base-url` overrides it. Pass `--model` to select
another available Gemini model. No GPU, dataset, PyTorch, or checkpoint is
needed. Each score is printed and saved in `scores.jsonl`; once all scoring
finishes, `scored_predictions.jsonl` and `score_metrics.json` contain the
individual scores and overall/category averages. The score-only command does
not modify the input or overwrite previous results. If a request fails,
partial scores remain; rerun with a different output directory to start again.
Only transfer predictions where permitted: they contain questions, reference
answers, and model-generated answers, and scoring sends them to Google.

## Main commands

```text
event-llm validate-data
event-llm prepare-review
event-llm review
event-llm import-review
event-llm train
event-llm evaluate
```

Run focused tests with `pytest`.

