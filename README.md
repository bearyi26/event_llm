# Predictive Event Features for Event-Language Understanding

This repository implements frozen F3 and Nemotron-Labs-Diffusion 3B with a
trainable event adapter, single-stage F3+CLIP instruction training,
autoregressive and masked-token diffusion adaptation,
and CLIP-style and voxel-CNN comparisons. The CLIP branch uses event-polarity
images and original image-pretrained CLIP weights rather than EventGPT's
fine-tuned checkpoint; it is therefore not an exact reproduction of EventGPT.

## Requirements

- Python 3.11 or newer
- NVIDIA GPU with BF16 support recommended. Memory requirements depend on
  event counts, window count, micro-batch size, and F3 fine-tuning.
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
and `p` arrays. The loader creates successive 20 ms windows. New F3 runs use a
fixed 640-by-480 source field, validate event coordinates against it, and
uniformly resize and center it in the F3 field, preserving its aspect ratio.
F3 receives normalized `(x, y, t, p)` event coordinates. CLIP renders on the
same fixed 640×480 source field; voxel preprocessing infers observed dimensions.
Because EventGPT's files use NumPy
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
event files. By default only the adapter is optimized; F3 and Nemotron remain frozen.
With a fixed seed and dataset availability, training-size subsets are nested
and validation examples stay fixed across training limits. Wait for the dataset
download to finish before making final comparisons.
Full-resolution F3 features are recomputed rather than cached to avoid the
substantial disk space needed for 640-by-480 feature fields.
During training, frozen F3 features stay on the GPU for the adapter instead of
being copied to the CPU and back; this reduces transfers but can increase GPU
memory use.
Use smaller `--train-limit` and `--validation-limit` values for a smoke run
while the full dataset is downloading.

For experimental joint F3 and adapter training, add `--finetune-f3`.
Nemotron stays frozen; the F3 future-event prediction
head is not used by the answer loss. F3 features are recomputed instead of
cached. New training runs compile F3 on CUDA and use normal autograd, retaining
activations rather than recomputing them. Compilation has an initial warm-up
cost and may change floating-point results slightly, including generated text.
Use `--no-f3-compile` for eager F3. If memory is insufficient, enable
`--gradient-checkpointing` to recompute F3 and adapter spatial-encoder
activations, or reduce the micro-batch/window-batch size.
Checkpoints include both `adapter.pt` and `f3.pt`, which must be
kept with `config.json` for evaluation. Feature caching is disabled for these
checkpoints, including validation and later training from them. Warm starts
load weights, not optimizer state. This is a separate experiment from the
proposal's frozen-F3 baseline and does not guarantee better predictions.

F3 event-file loading and CPU window preparation are prefetched by two threads
per rank by default (`--data-workers 2`). The bounded queue holds at most twice
that many pending clips; GPU feature extraction and autograd stay on the main
training thread. Results retain training order and loader errors propagate.
Use `--data-workers 0` for synchronous loading. This overlaps CPU preparation
with GPU work; it does not introduce a separate CUDA transfer stream.
Compilation, checkpointing and worker settings are recorded in new checkpoints;
older checkpoints retain eager evaluation unless their config enables compilation.
Normal joint training with three windows and all losses exceeded a 32 GB
RTX 5090 at micro-batch size 4 in a diagnostic; start with
`--micro-batch-size 2 --gradient-accumulation-steps 32` for normal autograd.
The global accumulation-group size stays 32, but the grounding pairs change
with the micro-batch size. Use `--gradient-checkpointing` if retaining
micro-batch size 4 is required.

For joint fine-tuning, `--f3-window-batch-size 2` batches up to two nonempty
event windows through F3 at a time; the default of 1 retains sequential
processing. This is separate from the example `--micro-batch-size` and global
gradient accumulation. Window batching is opt-in and requires `--finetune-f3`
and the supported variable, non-upsampling F3 architecture. It can use
substantially more GPU memory; test the intended settings on a small training
run before scaling up, and reduce the window or example batch size if needed.
It is not guaranteed to improve throughput on every GPU or workload.
F3 features remain uncached, and numerical results may differ slightly due to
floating-point accumulation order.

### Single-stage F3 + CLIP instruction training

The `f3`, `clip`, and `f3-clip` backends train from scratch in one stage with
frozen pretrained encoders and frozen Nemotron. Their default objective is
autoregressive language NLL only, with no classification, CLS query, or
grounding loss. All three use the same 128-query resampler and language
projection. Run each with the same split, seed, window count and budget.

For fused or CLIP-only training, `--event-class-loss-weight 0.3` enables the optional
auxiliary classifier with a dedicated CLS query plus 128 language queries.
The CLS query is excluded from Nemotron's input; both objectives train in one
stage with frozen encoders. Classification uses ImageNet synset labels from
event paths; unlabeled driving examples contribute language loss only.
The existing loss normalizes classification by the full micro-batch size,
including unlabeled examples. Validation and best-checkpoint selection remain
language-loss-only. The fusion launcher enables this objective and writes to
`runs/f3_clip_instruction_cls03_cosine`, preserving the earlier runs.

The fusion launcher uses `--lr-schedule cosine`: the learning rate rises
linearly over the first 5% of optimizer updates, then follows a cosine decay
to 10% of its peak on the final update. The peak is set by `--learning-rate`;
`--warmup-ratio` and `--min-lr-ratio` control the fractions. Updates count
global accumulation groups, including the final partial group each epoch.
For a nonzero warmup ratio, the warmup count is rounded to the nearest update
and clamped to at least one and at most one fewer than the total. The first
warmup update uses `peak / warmup_updates`, and its last uses the peak.
With only one total update there is no warmup and that update uses the
minimum rate; a zero warmup ratio starts directly in cosine decay.
Per-epoch metrics record the last learning rate used, and training progress
records it at each logging interval. Other train commands retain a constant
learning rate unless cosine is selected. An already-running process does not
pick up changes to the launcher. Checkpoints do not resume optimizer or
scheduler state; an initialized checkpoint starts a fresh schedule.

The F3 CNN uses kernel/stride 4/4, 4/4, and 3/2, reducing each 640×480
field to a 20×15 grid (300 tokens). Frozen CLIP ViT-B/32 provides 49 patch
tokens per 224×224 event image; its CLS token is excluded. Both branches use
the same 20 ms observation intervals and independently learned spatial,
temporal and modality embeddings. They are separately normalized and projected
to the shared 512-dimensional context before token concatenation. Three full
windows yield 900, 147, and 1,047 input tokens for F3, CLIP, and fused,
respectively. Empty windows are masked; no CLIP upsampling or fusion
Transformer is used. Longer clips require a larger `--max-windows`.

Run `bash scripts/train_f3_clip.sh`, or use the following command and adjust
paths and batch size for your hardware. The script precomputes the CLIP cache
for the selected training and validation files before training, and uses four
CPU prefetch threads per modality and rank. This uses additional CPU and
memory; compare examples per second rather than GPU power.

```bash
.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli train \
  --distributed --backend f3-clip --data-root /workspace/datasets \
  --annotations /workspace/datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl test.jsonl \
  --train-limit 50000 --validation-limit 1000 --epochs 15 \
  --micro-batch-size 1 --gradient-accumulation-steps 32 \
  --data-workers 4 --precompute-clip-cache \
  --output-dir runs/f3_clip_instruction
```

Use `--backend f3` or `--backend clip` with separate output directories for
the standalone comparisons. No semantic-adaptation checkpoint is required.
Run `bash scripts/train_f3.sh` for the F3-only baseline, which writes to
`runs/f3_instruction_cls03_cosine` and refuses to overwrite an existing run. It
is the F3+CLIP launcher with the CLIP branch removed: the same F3 CNN,
resampler, CLS query, objective, data, and schedule. It has 300 instead of 349
input tokens per window and about 9.61M trainable parameters (1,000 classes)
instead of 10.03M.
Run `bash scripts/train_clip.sh` for the CLIP-only baseline, which writes to
`runs/clip_instruction_cls03_cosine` and refuses to overwrite an existing run.
It matches the fusion launcher's data, batch size, epoch count, LR schedule,
and dedicated CLS-query classification objective. Only the CLIP encoder supplies
features; the CLIP-only baseline does not use cache precomputation.
To wait until GPUs 0 and 1 each use at most 512 MiB before starting it, run
`bash scripts/wait_train_clip.sh`. The script checks every 60 seconds and
selects those two GPUs; it rejects a conflicting `CUDA_VISIBLE_DEVICES` setting.
This is a point-in-time memory check, not a reservation: another process could
claim a GPU before training starts. The normal output overwrite check still
applies.
F3 fields are recomputed; frozen CLIP patches are cached independently, even
in the fused backend. `--no-feature-cache` disables CLIP caching in training.
`--precompute-clip-cache` is optional and requires `f3-clip` or `event-clip`
with caching enabled. It shifts CLIP work to a pre-training phase rather than eliminating
it, and reuses existing cache entries. Train and validation files are split
across ranks and processed in batches of up to `--micro-batch-size` files per
rank. The cache needs disk space; changing a cache-keyed input or model
requires new entries. Without precomputation, CLIP cache reads and CPU image
preparation are prefetched, and cache misses within each micro-batch are
encoded together. `--data-workers 0` disables prefetch.
These settings do not change a process that is already running.
New adapters are not compatible with older adapter checkpoints.

The training configuration records trainable parameter and per-window input
token counts, including the maximum across configured windows. Each epoch's
`train_metrics.jsonl` records training-only elapsed
time, global examples/second, and rank-0 peak allocated and reserved CUDA
memory (GiB), excluding validation. Cache warm-up, batch size, window count,
and data loading affect throughput; use the same settings for comparisons.

### Single-stage raw events + CLIP instruction training

`--backend event-clip` replaces frozen F3 with deterministic event voxels. This
controls the available event information and downstream processing, rather
than F3's learned feature width:

| Property | Raw events + CLIP | F3 + CLIP |
| --- | --- | --- |
| Sensor resolution / windows | 640x480, up to 3 x 20 ms | same |
| Temporal resolution | 20 bins per window (1 ms) | about 1 ms timestamp quantization |
| Polarity | ignored (unsigned counts, no cancellation) | ignored by pretrained F3 |
| Input per window | 640x480x20 log1p event counts | 640x480x32 learned F3 field |
| CNN | 128 -> 256 -> 512, kernels 4/4/3, strides 4/4/2 | same; only the first conv's input channels differ |
| Tokens per window | 300 event + 49 CLIP | 300 F3 + 49 CLIP |
| CLIP, embeddings, resampler, CLS head, frozen Nemotron, loss | identical | identical |
| Trainable parameters (1,000 classes) | 10,003,048 | 10,027,624 |

The 24,576-parameter gap, (32 - 20) x 128 x 4 x 4 or 0.245%, comes from the
first convolution alone.

Time bins use the same windows as `make_event_windows`. Window `k` covers
`[t0 + k*20 ms, t0 + (k+1)*20 ms)`, where `t0` is the first event. Within a
window, bin `b` covers the start-inclusive interval `[start + b ms, start +
(b+1) ms)`. Bins are computed from raw microsecond timestamps in float64, so an
event at exactly 1 ms goes to bin 1. F3's reverse-time encoding instead floors
`(window_end - t)` to whole milliseconds. Its buckets are end-inclusive, so the
resolution matches but the bucket edges are not identical. The bin convention,
bin count, and polarity flag are part of the extractor identity
(`event-voxel-640x480-20bins-unsigned-log1p-forward-start-inclusive-float64-us-v1`).
They are also saved in the checkpoint config as `event_time_bins`,
`event_voxel_polarity`, and `event_voxel_bin_convention`.

Prefetch threads compute sparse cell indices on the CPU, about 6 ms per
sample. The dense `[B, T, 640, 480, 20]` tensor is built on the GPU, like F3
fields, and is not cached to disk. The CLIP branch still uses polarity-colored
renderings, identical in both models.

Run `bash scripts/train_event_clip.sh`. It matches `train_f3_clip.sh`: same
data, batch size, 20 epochs, 0.3 classification loss, no grounding loss, and
the 5% warmup / cosine-to-10% schedule. It writes to
`runs/event_clip_t20_instruction_cls03_cosine` and refuses to overwrite an
existing run. `validate_grounding` reports `swapped_event`, `swapped_clip`,
and `swapped_both` ablations for these checkpoints.

To start any two-GPU launcher automatically once GPUs 0 and 1 are idle, run
`bash scripts/wait_gpu_train.sh event_clip` (or `clip` / `f3` / `f3_clip`). It uses
the same checks as `wait_train_clip.sh`; `GPU_FREE_THRESHOLD_MIB` (default 512)
and `GPU_POLL_SECONDS` (default 60) override the idle threshold and interval.

### Legacy two-stage alternative

The optional semantic-adaptation pipeline first trains a CLS classifier without loading
Nemotron, then starts instruction training from the best semantic checkpoint.
It is a separate legacy experiment, not part of the language-only comparison.
Each stage has its own best checkpoint and optimizer; stage two loads stage-one
F3 and resampler weights but starts a fresh optimizer.

Run both stages sequentially with `bash scripts/train_two_stage.sh`. The script
stops on failure and refuses to overwrite either existing output directory.
The equivalent individual commands are shown below.

Download the official ImageNet class order and names once:

```bash
curl -L https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/data/_info/imagenet_synsets.txt \
  -o /workspace/datasets/imagenet_synsets.txt
curl -L https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/data/_info/imagenet_synset_to_lemma.txt \
  -o /workspace/datasets/imagenet_synset_to_lemma.txt
```

Stage one selects unique ImageNet-labeled event streams from the existing
EventGPT annotations, using the existing event-file train/validation split.
Fixed validation and reviewed test event files are excluded. Paths without a
valid ImageNet synset directory are ignored. It writes the exact train and
validation manifests, uses the official 1,000-class index order, freezes F3 for
the first three epochs, then trains F3 and the resampler. Validation top-1
accuracy selects the checkpoint:

```bash
.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli semantic-adapt \
  --distributed --data-root /workspace/datasets \
  --annotations /workspace/datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl test.jsonl \
  --imagenet-synsets /workspace/datasets/imagenet_synsets.txt \
  --imagenet-synset-names /workspace/datasets/imagenet_synset_to_lemma.txt \
  --train-limit 50000 --validation-limit 1000 \
  --epochs 15 --freeze-f3-epochs 3 \
  --learning-rate 1e-4 --f3-learning-rate 1e-5 \
  --micro-batch-size 4 --gradient-accumulation-steps 32 \
  --save-every-epoch --visualize-every-epoch --visualization-examples 3 \
  --output-dir runs/f3_semantic_stage1
```

Stage two loads both stage-one F3 and adapter weights. It freezes F3 for its
first three epochs, then jointly tunes F3 and the adapter. The shared CLS
classifier remains active as an auxiliary loss, and the language branch uses
all 129 tokens, including CLS:

```bash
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
```

Use the same annotations, data root, fixed test set, validation settings, and
seed in both commands so the validation data remain aligned. The training
limits may differ: Stage 1 selects unique labeled streams from its selected
annotation rows, whereas Stage 2 trains on instruction rows. The stage-one
checkpoint records the official class order and can be
evaluated for top-1/top-5 validation accuracy from `train_metrics.jsonl`.
Full-resolution features are not cached while F3 is fine-tuned.
F3 output features are stored in FP16 in all phases and converted to FP32 by
the adapter; this does not change F3's internal computation precision. The
FP16 conversion can round features and small gradients.

With these options, the best checkpoint remains in each stage's output directory
and each epoch's model weights and configuration are saved under
`checkpoints/epoch_001/`, `epoch_002/`, and so on. These are weight-only
checkpoints: optimizer state is not saved and exact training resumption is not
supported. Use new output directories; existing epoch directories are not
overwritten. Saving every epoch increases disk usage.

After each epoch, `visualizations/training.png` is updated; Stage 1 also
updates `accuracy.png`. `examples_epoch_001.html` and the matching JSON show
held-out examples with observed event-polarity images and classification
predictions versus labels in Stage 1, or generated answers versus references
in Stage 2. Stage 2 generation defaults to at most 64 new tokens; use
`--visualization-max-new-tokens` to change it. Generation and image rendering
add time. The images are observed events, not predicted future events; neither
stage trains the F3 future-event prediction head.

### Adapt F3 before freezing it

`pretrain-f3` trains the event encoder without loading Nemotron or using answer
text. It supports `predictive` (future events), `joint` (future events plus an
object-class head), and `probe` (only a linear head, F3 frozen). This is an
experimental domain-adaptation path, not a reproduction of F3's full original
training data or schedule.

The pilot takes the first complete 20 ms context followed by a disjoint 20 ms
future interval from each selected event file. It uses upstream-style centered
sensor coordinates, reverse-time 1 ms context bins, forward-time binary future
occupancy, a valid-sensor mask, and class-balanced voxel focal loss with gamma
2. Loss normalization matches upstream, including masked padding in the mean.
Clip slicing uses explicit half-open intervals rather than upstream's HDF5
millisecond-index mapping. Polarity is ignored by the released prediction head.
New pilot runs use the same fixed 640-by-480 source field and reject coordinates
outside it. Sensors larger than F3's field fail explicitly, rather than being
silently resized.
Context counts above 800,000 are deterministically subsampled; future occupancy
uses all events. Short clips or empty context/future intervals are reported in
the manifest, not treated as valid training pairs.

Training is sampled by **distinct event file**, not QA row. All fixed test and
validation event files are excluded, including validation files not selected
for pilot evaluation. The original 1,000-row validation split is reconstructed
before selecting distinct evaluation files. With the same seed, file counts
and label options, frozen and adapted probes use the same event files.

For a small predictive pilot using both GPUs:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 \
.venv/bin/torchrun --standalone --nproc-per-node=2 -m event_llm.cli pretrain-f3 \
  --distributed --data-root /workspace/datasets \
  --annotations /workspace/datasets/EventGPT_Instruction_Subset.json \
  --test-jsonl /workspace/eventgpt_snapshot_20261129T210740Z/test.jsonl \
  --validation-data-root /workspace/eventgpt_snapshot_20261129T210740Z \
  --train-files 5000 --validation-files 128 --epochs 3 \
  --objective predictive --learning-rate 1e-6 --accumulation-steps 8 \
  --micro-batch-size 2 \
  --output-dir runs/f3_predictive_pilot
```

For semantic supervision, supply `--objective joint --class-labels labels.csv`.
The checked CSV must contain `event_data,class_id`, with one row per labeled
event file. Unlisted files contribute only predictive loss. Alternatively,
explicitly opt in to `--filename-class-labels`, which derives **weak, unverified**
synset IDs from supported paths. Do not equate these with reviewed labels or
general scene/action supervision. The default class-loss weight is `0.001`;
log both component losses and tune on validation rather than assuming this
weight is optimal. Use a new output directory for each run.

To establish recognition baselines, run the same command with `--objective
probe --filename-class-labels` (or the checked CSV) and a new output directory.
Then repeat that probe with `--encoder-checkpoint runs/f3_predictive_pilot`.
Use identical probe settings and seed. Probes select labeled training files,
freeze F3, normalize pooled 4-by-4 sensor-region features, and train only a
fresh linear classifier. Reported top-1, top-5 and class-balanced top-1 cover
only validation labels seen in training; known-label coverage and represented
class counts are reported alongside them. A tiny known-class subset is not
evidence of general recognition quality.

The default F3 learning rate is `1e-6` and the classifier rate is `1e-3`.
AdamW rates decay linearly to 10% over the requested optimizer updates.
`--accumulation-steps` counts global event files per update.
`--micro-batch-size` controls actual event files per GPU forward pass (default
1). For example, two GPUs, micro-batch 2 and accumulation 8 use two forward/
backward passes per GPU per update. Uneven final batches retain their
per-file weighting. Variable-length event lists are concatenated and scattered
into separate feature fields, then processed together by F3's convolutional
backbone. Activation checkpointing remains enabled for trainable F3. Start at
2 and measure peak memory and throughput; larger event counts increase memory
requirements, and filling VRAM is not itself a speed improvement. A requested
micro-batch larger than the local accumulation group cannot increase the
effective batch. Mini-batching supports the published non-upsampling F3
architecture; unsupported variants fail explicitly.

Preparation and validation print progress, and training logs report rank
zero's peak allocated GPU memory. The pilot
records an epoch-zero baseline and every epoch in `metrics.jsonl`, and saves
the best predictive-loss encoder (best class-loss head for probes), including
epoch zero if adaptation never improves that criterion. Joint selection is
still by predictive loss, **not semantic accuracy**; compare fresh frozen
probes before deciding to scale up.

Exports contain `f3.pt`, `config.json`, `manifest.json`, and, for supervised
runs, `classifier.pt`. They are weight exports, not optimizer-resume snapshots.
Output directories must not already exist. The manifest records selected
files, held-out exclusions, skipped clips and audited clip statistics.

Once an encoder passes the recognition check, train a **fresh** language
adapter using the existing `train` command with
`--f3-checkpoint runs/f3_predictive_pilot`, the same test and validation split,
and a new output directory. Do not combine it with `--init-checkpoint`.
F3 is frozen unless `--finetune-f3` is explicitly supplied. Reverse-time
encoding and sensor centering are restored automatically. Downstream
checkpoints include the F3 weights; SHA-256 identities isolate feature caches
and detect mismatched weights during reload. Existing checkpoints retain
their original preprocessing and caching behavior. For a matched original-F3
adapter control, use `--f3-reverse-time --f3-center-sensor` without an adapted
checkpoint.

To train on newly downloaded data while retaining validation examples from a
frozen snapshot, pass `--data-root` for the expanded dataset and
`--validation-data-root` for the snapshot. Use the same annotations, test
file, seed, validation fraction, and validation limit as the original run.
Training excludes the selected validation and test event files. Keep the
snapshot unchanged and compare the checkpoint's `validation_ids_sha256` when
comparing runs; `validate_grounding` also verifies that hash.

New F3 adapter runs encode event age from each fixed window end in 1 ms bins,
normalized by the window duration. This matches the time-coordinate convention
of the upstream F3 loader for the default 20 ms window. A partial final window
still uses the configured fixed endpoint. Event selection and spatial
normalization differ from upstream. Use `--no-f3-reverse-time` to train with
the previous forward-time convention. Existing checkpoints retain their saved
convention when evaluated or warm-started; pass `--f3-reverse-time` explicitly
to warm-start a forward-time adapter with reverse-time inputs instead.

Fresh F3 runs default to the official DSEC `640x480x20_patchff_ds1_small`
configuration and `patchff_fulldsec_small_20ms.pth` checkpoint. The fixed
640-by-480 sensor maps directly to the F3 field without spatial resizing or
centering; coordinates are still normalized for F3. Out-of-bounds events raise
an error. The model weights are downloaded into the PyTorch Hub cache.

The new unpooled architecture requires native VGA F3 features and does not
support input resizing, polarity-count maps, or the former M3ED model. F3
pretraining's separate predictive/probe path is unchanged.

### Cross-attention resampler

Fresh F3 training sends each full **640×480×32** F3 field directly through
three trainable convolutions: kernel 4/stride 4 to **160×120×128**, then
kernel 4/stride 4 to **40×30×256**, then kernel 3/stride 2 to
**20×15×512** (with the default hidden size). The 300 spatial tokens per
window receive learned spatial, temporal and modality embeddings. Three 20 ms
windows give up to 900 F3 tokens; empty windows are masked. A shared two-layer
Transformer processes 128 cross-attended queries before the language projection.
Do not pass `--pool-size` or `--resampler-architecture conv_mlp` for F3
training; this architecture is named `spatial_downsample`.

The full fields and larger attention context increase memory and computation.
Start with a small micro-batch and test GPU capacity. The adapter is trained;
F3 and Nemotron remain frozen unless `--finetune-f3` is selected for F3.
This is a new architecture requiring a fresh compatible adapter checkpoint;
improvements in answer quality are not guaranteed.

Autoregressive F3 training defaults to `--micro-batch-size 1` and
`--grounding-loss-weight 0`. The optional legacy pairwise
grounding loss encourages a reference answer to be more likely with its
own event features than with features from another example in the same
micro-batch. Pairs with the same event or identical reference answers are
excluded, as are same-class paths and highly similar answers to the same
question. Matched and shifted comparisons reuse the same adapter output for
each event, avoiding independent adapter dropout for the same features.
This is experimental: different scenes may still share an answer, so false
negatives are possible. It requires autoregressive mode and a
micro-batch size of at least two and at least two examples per rank in a full
gradient accumulation group. Singleton and filtered-out pairs do not contribute
the ranking term. The loss increases compute and memory use and does not
guarantee better predictions. Training loss includes the ranking term;
validation loss remains ordinary answer-token cross-entropy. Use
`--grounding-loss-weight 0` to disable grounding, including when using
`--micro-batch-size 1`. Diffusion and non-F3 backends keep grounding disabled
by default.

Autoregressive F3 training defaults to `--event-class-loss-weight 0`. Optional
legacy class supervision derives weak synset labels from matching
`n########/n########_...` event paths, ignores unlabeled rows, and learns the
classifier and shared resampler using cross-entropy alongside language loss.
If explicitly enabled, a dedicated CLS token's classifier gradients flow
through the shared cross-attention and Transformer, including the 128 language
tokens, without training the language projection. Classification and language
loss share one resampler pass and its dropout realization; there is no
additional language-model forward pass.
Labels are assumed to describe the recording and should be verified before use;
class supervision does not establish that generated answers are grounded.
The checkpoint stores the training class vocabulary. A resampler checkpoint
without a classifier can be warm-started using `--init-checkpoint`; the new head
starts randomly initialized. Use a new output directory. With a saved classifier,
`validate_grounding` reports top-1 and top-5 accuracy only for validation rows
whose path-derived classes occur in that training vocabulary.
The new spatial CNN and embeddings require freshly initialized adapters.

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
to 2 for autoregressive F3 and 1 otherwise. Increase it if memory and
throughput measurements allow. With the default
global accumulation of 8 on two GPUs, the largest effective micro-batch per
GPU is 4. Larger batches can run out of memory depending on answer lengths.
Diffusion mode supports parallel micro-batches with one Nemotron forward per
micro-batch. Each example uses independent diffusion masking. Invalid visual tokens are removed, and
variable-length sequences are right-padded. A local SDPA attention backend
supplies a non-causal key-padding mask that NVIDIA's diffusion attention otherwise
discards; padding cannot influence valid tokens. The original attention backend
is restored after the forward, leaving autoregressive and cached diffusion
inference unchanged. No NVIDIA source files or model weights are modified.
`scripts/train_f3_clip_diffusion.sh` uses micro-batch size 4. Larger values are
supported, but GPU memory depends on the longest sequence in the padded batch;
increase only after measuring memory use. Gradient accumulation remains available
for larger optimizer batches. Joint mode uses separate AR and diffusion forwards
with a shared visual encoding; it generally needs more memory than either mode.

Fresh F3 and CLIP features and their window masks stay on the extractor's device
through adapter consumption, avoiding a GPU-to-CPU-to-GPU round trip. Disk cache
payloads remain on CPU for portability. Cache hits are uploaded once on the
consumer thread (CLIP prefetch workers still read CPU tensors); cache misses
retain their live GPU tensors even when a CPU copy is written to disk. Disabling
feature caching avoids that serialization copy. Features are not retained in an
unbounded GPU cache across the dataset.

Rank 0 prints training and validation progress on the first step, every
`--log-every` optimizer updates or validation micro-batches, and at phase end,
and writes the same information to
`progress.jsonl` in the output directory. It includes examples processed,
running loss, elapsed time, an estimated remaining time for the current phase,
and rank 0's allocated and reserved GPU memory. The estimate can vary.
`train_metrics.jsonl` contains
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

### Check validation grounding

The following supports autoregressive F3, CLIP and F3+CLIP checkpoints. It
reconstructs the checkpoint's held-out validation split and checks its hash
before comparing reference-answer loss with matched, swapped, zeroed and
temporally shuffled features. It also generates answers for inspection:

```bash
python -m event_llm.validate_grounding \
  --data-root "$DATA_ROOT" \
  --annotations "$DATA_ROOT/EventGPT_Instruction_Subset.json" \
  --test-jsonl data/test.jsonl --checkpoint runs/f3_clip_instruction \
  --output-dir runs/f3_clip_validation --count 128
```

For fused checkpoints, `swapped_f3_loss` replaces only F3 features and their
mask, while `swapped_clip_loss` replaces only CLIP features and their mask.
`swapped_both_loss` (also named `swapped_loss` for compatibility) swaps both.
Each uses the next validation example with a different event stream. A shared
deterministic cyclic permutation shuffles nonempty temporal windows in both
modalities together, preserving their alignment and leaving empty windows in
place. `temporal_permutation` records each output window's source index.
Examples with fewer than two nonempty windows have null temporal results and
are excluded from temporal summary statistics. The report includes the count,
mean loss, matched-better fraction and median loss difference for each
ablation. Frozen CLIP features are cached independently of F3.

The output directory must be new. A lower matching loss than shifted loss
suggests sensitivity to the event, not necessarily correct grounding. The
median shifted-minus-matched loss shows whether the average is driven by
outliers. It also measures the RMS of valid event embeddings and actual
question-token embeddings, reporting per-example values and mean ratios.
These are magnitude diagnostics, not evidence of semantic alignment.
The generated validation JSONL can also be scored with
`event_llm.score_predictions` before selecting a checkpoint; its category is
`validation`, not a reviewed test category. Scoring sends the validation
questions, references, and predictions to the provider. The reported unigram
token F1 is only a lexical proxy, not semantic accuracy;
inspect the predictions and use independent evaluation for final quality. For
checkpoints with the auxiliary classifier, the report also includes top-1 and
top-5 class accuracy on validation paths with a class seen during training.

Plot the epoch losses and, optionally, the grounding loss differences:

```bash
python -m event_llm.visualize \
  --metrics runs/f3_nemotron/train_metrics.jsonl \
  --grounding-predictions runs/f3_nemotron_validation/predictions.jsonl \
  --output-dir runs/f3_nemotron_plots
```

Omit `--grounding-predictions` to generate only `training.png`. The grounding
plot compares swapped and zero-input loss with matched loss for each example;
positive values indicate sensitivity, not proof of correct reasoning. Training
loss can include auxiliary terms, while validation loss is answer loss only.
For raw event-window images, the existing `review` interface renders event
polarity frames; these are not attention maps or original color images.

## Baselines and diffusion

Use the same data, split seed, training budget, reviewed test set, and evaluation
settings for each comparison. Select the backend with `--backend clip` or
`--backend voxel` on either training command above, and give each run its own
`--output-dir`. Evaluate each checkpoint using the evaluation command below.

The CLIP baseline renders red/blue polarity frames over the same time windows
as F3, uses frozen `openai/clip-vit-base-patch32`, and feeds patch tokens into
the shared resampler. The first run downloads CLIP weights.
`--clip-model` can point to a compatible Hugging Face CLIP vision model and
processor exported from an EventGPT checkpoint; the image-pretrained default
is **not** EventGPT's event-fine-tuned encoder. The voxel baseline forms
five time bins per 20 ms window with separate polarity channels, then jointly
trains a small CNN and adapter. The frozen language model is shared.

For the secondary experiment, train a separate F3 or F3+CLIP adapter with
`--mode diffusion` and the same budget as the corresponding autoregressive run.
Training uses NVIDIA-style uniform diffusion masking with mask probabilities
sampled from `[eps, 1]`, `eps=1e-3`, and inverse-\(p_{\text{mask}}\) weighted
masked-token cross-entropy. The diffusion run uses the diffusion objective only.
By default, the weighted loss sums are divided by the total number of eligible
answer tokens, including EOS, across the entire optimizer batch, micro-batches
and distributed ranks. There is no additional division by batch size.
`--diffusion-loss-normalization legacy_per_example` restores the former
per-example averaging. The default objective is different from NVIDIA's external
masked-token-count normalization.
No token is forced to be masked; zero-mask samples contribute a differentiable
zero language loss.
Event-class supervision and micro-batches are supported. Grounding ranking loss
and autoregressive answer loss remain excluded from the diffusion path.

For an experimental inference-aligned objective, add
`--diffusion-training-block-size 32` to a diffusion training command. Each
example selects one answer block uniformly: the visual/question prefix and
previous clean answer tokens use causal attention, while the active noisy block
attends bidirectionally to itself and the preceding context. The active block
is padded with mask tokens past the reference EOS; those positions are visible
to attention but excluded from the loss. EOS itself is supervised when masked.
With the default global normalization, if example `i` has `K_i` blocks and
`N_i` answer tokens, its sampled block's inverse-probability-weighted loss sum
`S_i` contributes `K_i * S_i`; the batch loss is
`sum(K_i * S_i) / sum(N_i)`. This corrects uniform block sampling for shorter
final blocks. The legacy option instead averages selected-block token losses
per example.
Previously trained adapters do not acquire this attention pattern without
training; compare the approaches on the same data and budget.
`bash scripts/train_f3_clip_diffusion.sh` runs this experiment with the existing
F3+CLIP training budget and writes to
`runs/f3_clip_instruction_diffusion_block32_global`, leaving earlier runs untouched.
The evaluation waiter below still defaults to the original run; pass the new
run directory explicitly if using it. Its fixed loss cutoff is not directly
comparable across the two training objectives.

For joint training, run:

```bash
bash scripts/train_f3_clip_joint.sh
```

This trains the same F3+CLIP adapter for 20 epochs: one AR-only warmup epoch,
then 19 epochs with `AR loss + 0.3 * diffusion loss + 0.3 * event class loss`.
It writes to `runs/f3_clip_instruction_joint_block32_global`, refusing to overwrite an
existing run. Both language losses share the adapter output but use separate
Nemotron forwards, with the language model frozen. The micro-batch is 1 to reduce
peak memory; gradient accumulation remains 32 examples globally. `--mode joint`
defaults to block size 32, `--joint-diffusion-weight 0.3` and no AR warmup; use
`--joint-ar-warmup-epochs` to enable it. Warmup checkpoints are saved by epoch,
but cannot become the best checkpoint. Validation always uses the joint language
objective, excluding class loss, and epoch metrics separately report
`train_ar_loss`, `train_diffusion_loss`, `validation_ar_loss`, and
`validation_diffusion_loss`. Warmup training diffusion loss is null.
Epoch and progress diffusion metrics aggregate the numerator and answer-token
count across examples; AR and classification terms remain example-averaged.
Training metrics span updates made during the epoch, not a single fixed model.

This is inspired by the [Nemotron training report](https://arxiv.org/html/2607.05722#S2),
not a reproduction of its dual-stream single forward or normalization:
we sample one block and normalize by all answer tokens. In NVIDIA's
[model code](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B/blob/main/modeling_nemotron_labs_diffusion.py),
the diffusion-only global reduction returns the masked-token count, not the
full answer-token count; its combined block-diffusion reduction also includes
the weighted AR sequence length.
The diffusion coefficient may need tuning because these normalizations differ.
Evaluate a joint checkpoint using either `--generation-mode autoregressive` or
`--generation-mode diffusion` with `event_llm.cli evaluate`; diffusion is the
default. The grounding validation command accepts the same option. For global
checkpoints it reports block-corrected per-answer grounding losses, then averages
those per-example values; this is not the global training loss.

Evaluation detects the mode from the checkpoint. Legacy diffusion checkpoints
default to 32-token blocks and autoregressive seeding. Block-trained checkpoints
default to their training block size and fully masked blocks with no AR seed.
Use `--diffusion-seeding ar` or `--diffusion-seeding none` to compare either
decoding method on the same checkpoint; `auto` selects the checkpoint default.
The default confidence threshold is 0.9. Tokens are denoised adaptively
by committing all tokens above the threshold and at least the highest-confidence
token per step. Causal prefix KV is cached; bidirectional denoising processes only
the active block without modifying that cache. Completed blocks are cached
causally before starting another block. NFE counts every actual encoder call,
including initial prefill and intermediate cache updates.
An explicit `--diffusion-steps` budget forces all unresolved tokens to decode on
its final step; mask tokens never enter the returned answer. Positive temperature
scales Gumbel sampling noise. Use `--diffusion-block-size`,
`--diffusion-steps`, and `--diffusion-confidence-threshold` to override.

Diffusion sampling preallocates the output and position buffers and uses
fixed-size per-block head and selection tensors, without boolean indexing or
`nonzero()` inside denoising. One sampler-side scalar host decision per pass
preserves adaptive stopping and early EOS; the complete loop is therefore not
CUDA-graph-capturable. Backbone internals can still perform additional scalar reads.
Greedy confidence retains softmax-plus-max: a bounded shared-GPU benchmark on an
RTX 5090 with 32-by-131072 float32 logits measured about 0.039 ms, versus 0.051 ms
for max-plus-logsumexp. These are kernel measurements, not an end-to-end speedup
claim; evaluating already-resolved positions in the fixed-size head can add work
late in a block.

Diffusion grounding validation uses the checkpoint's training objective and shares
the same timestep, token mask, and selected block (if applicable) across matched, swapped, zero, temporal, and
branch ablations for each example. It averages four independent paired draws
by default (`--diffusion-noise-draws` in `event_llm.validate_grounding`).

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

For the four-file validation comparison bundle, run
`bash score_validation_bundle.sh` from the extracted bundle. It requires
`GOOGLE_API_KEY` and writes each candidate's scores to a separate directory.
It makes 512 API requests, which may incur charges and send the validation
questions, reference answers, and predictions to Google. If scoring stops,
the scorer does not resume automatically; use a new output directory when
rerunning and retain any partial results.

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

### Waiting to test and score diffusion checkpoints

Export `GOOGLE_API_KEY` or `GEMINI_API_KEY`, then run:

```bash
bash scripts/wait_test_diffusion.sh
```

This waits until GPU 0 uses at most 512 MiB, then selects every saved diffusion
checkpoint with validation loss **<= 1.25** under
`runs/f3_clip_instruction_diffusion/checkpoints/`. Selection happens after the
wait, so newly saved epochs are included. Each selected checkpoint generates
answers for the fixed 100-example `test.jsonl` with 128 maximum new tokens,
32-token diffusion blocks, 32 maximum denoising steps and confidence threshold
0.9. Its predictions are then scored with `gemini-4-hydrogen` through Google's
API (charges apply; questions, references and predictions are sent to Google).

Results go to `runs/f3_clip_instruction_diffusion/test_loss_le_1.25/epoch_NNN/`,
with scores under each epoch's `gemini_hydrogen_scores/`. The script stops on
errors and refuses an existing output directory rather than overwriting results
or charging again silently. Partial results remain; to rerun, provide a new
output directory as the second argument. The first argument overrides the
training-run directory:

```bash
GPU_ID=1 GPU_POLL_SECONDS=30 bash scripts/wait_test_diffusion.sh \
  runs/f3_clip_instruction_diffusion runs/diffusion_test_retry
```

`GPU_FREE_THRESHOLD_MIB` overrides the memory threshold. Leave
`CUDA_VISIBLE_DEVICES` unset or equal to `GPU_ID`. Run inside tmux to survive
terminal disconnection. The memory check is not a GPU reservation; do not queue
other jobs on the selected GPU while this script runs.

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

