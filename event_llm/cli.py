from __future__ import annotations

import argparse
import json
from pathlib import Path

from event_llm.data import (
    export_review_candidates,
    import_reviewed_csv,
    load_eventgpt_examples,
    read_reviewed_examples,
    resolve_event_path,
)


DEFAULT_ANNOTATIONS = "datasets/EventGPT_Instruction_Subset.json"
DEFAULT_DATA_ROOT = "datasets"


def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)


def _validate_data(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    examples = load_eventgpt_examples(Path(args.annotations))
    path_presence: dict[str, bool] = {}
    for example in examples:
        if example.event_data not in path_presence:
            path_presence[example.event_data] = resolve_event_path(
                data_root,
                example.event_data,
            ).is_file()
    available = sum(path_presence.values())
    report = {
        "annotation_rows": len(examples),
        "unique_event_files": len(path_presence),
        "available_event_files": available,
        "missing_event_files": len(path_presence) - available,
        "data_root": str(data_root),
    }
    print(json.dumps(report, indent=2))
    if args.require_complete and report["missing_event_files"]:
        raise SystemExit(1)


def _prepare_review(args: argparse.Namespace) -> None:
    examples = load_eventgpt_examples(Path(args.annotations))
    count = export_review_candidates(
        examples,
        Path(args.data_root),
        Path(args.output),
        count=args.count,
        seed=args.seed,
    )
    print(
        f"Wrote {count} unique-scene candidates to {args.output}. "
        "Review each row, set keep to yes/no, and assign one category."
    )


def _import_review(args: argparse.Namespace) -> None:
    examples = load_eventgpt_examples(Path(args.annotations))
    count = import_reviewed_csv(
        Path(args.input),
        examples,
        Path(args.data_root),
        Path(args.output),
        expected_count=args.expected_count,
    )
    print(f"Wrote {count} manually checked examples to {args.output}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="event-llm",
        description="Train and evaluate an F3-to-Nemotron event-language adapter.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-data", help="Check annotations and downloaded event files")
    _add_dataset_arguments(validate)
    validate.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit with status 1 if any referenced event files are missing",
    )
    validate.set_defaults(handler=_validate_data)

    prepare = commands.add_parser(
        "prepare-review",
        help="Sample unique event streams for the manually checked test set",
    )
    _add_dataset_arguments(prepare)
    prepare.add_argument("--output", default="data/test_review.csv")
    prepare.add_argument("--count", type=int, default=100)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.set_defaults(handler=_prepare_review)

    review = commands.add_parser(
        "review", help="Review event streams and answers in a local browser"
    )
    review.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    review.add_argument("--annotations", default=None, help="Defaults to the annotation file under --data-root")
    review.add_argument("--input", default="data/test_candidates.csv")
    review.add_argument("--port", type=int, default=8765)
    review.set_defaults(handler=None)

    import_review = commands.add_parser(
        "import-review",
        help="Convert the completed review CSV into the fixed test JSONL",
    )
    _add_dataset_arguments(import_review)
    import_review.add_argument("--input", default="data/test_review.csv")
    import_review.add_argument("--output", default="data/test.jsonl")
    import_review.add_argument("--expected-count", type=int, default=100)
    import_review.set_defaults(handler=_import_review)

    train = commands.add_parser("train", help="Train the event-to-language adapter")
    _add_dataset_arguments(train)
    train.add_argument("--test-jsonl", default="data/test.jsonl")
    train.add_argument("--test-count", type=int, default=100)
    train.add_argument("--train-limit", type=int, default=20_000)
    train.add_argument("--validation-limit", type=int, default=1_000)
    train.add_argument("--validation-fraction", type=float, default=0.05)
    train.add_argument(
        "--validation-data-root", default=None,
        help="Reconstruct validation from this fixed snapshot while training from --data-root",
    )
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--mode", choices=("autoregressive", "diffusion", "joint"), default="autoregressive")
    train.add_argument(
        "--joint-diffusion-weight", type=float, default=0.3,
        help="Diffusion loss coefficient in joint mode",
    )
    train.add_argument(
        "--joint-ar-warmup-epochs", type=int, default=0,
        help="AR-only adapter training epochs before joint training",
    )
    train.add_argument(
        "--diffusion-eps", type=float, default=1e-3,
        help="Minimum and lower-range endpoint for uniform diffusion masking probability",
    )
    train.add_argument(
        "--diffusion-training-block-size", type=int, default=None,
        help="Opt into causal-prefix, bidirectional-block diffusion training with this block size",
    )
    train.add_argument(
        "--diffusion-loss-normalization", choices=("global_answer_tokens", "legacy_per_example"),
        default="global_answer_tokens",
        help="Globally average over full answer tokens, or retain legacy per-example normalization",
    )
    train.add_argument(
        "--backend", choices=("f3", "f3-clip", "clip", "event-clip", "voxel"), default="f3",
        help="event-clip fuses trainable raw-event voxels with frozen CLIP",
    )
    train.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    train.add_argument(
        "--event-time-bins", type=int, default=20,
        help="event-clip unsigned voxel time bins per window (= input channels; 20 gives 1 ms bins)",
    )
    train.add_argument("--gradient-accumulation-steps", type=int, default=8)
    train.add_argument(
        "--micro-batch-size", type=int, default=None,
        help="Maximum examples per GPU forward pass (default 1)",
    )
    train.add_argument(
        "--log-every", type=int, default=25,
        help="Log progress every N optimizer updates or validation micro-batches",
    )
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument(
        "--lr-schedule", choices=("constant", "cosine"), default="constant",
        help="Learning-rate schedule (default: constant)",
    )
    train.add_argument(
        "--warmup-ratio", type=float, default=0.05,
        help="Fraction of optimizer updates used for linear warmup with cosine scheduling",
    )
    train.add_argument(
        "--min-lr-ratio", type=float, default=0.1,
        help="Final learning rate as a fraction of the configured peak rate",
    )
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default=None)
    train.add_argument(
        "--distributed", action="store_true",
        help="Use all torchrun ranks for data-parallel training",
    )
    train.add_argument("--f3-model", default=None, help="F3 model (default: native 640x480; warm starts retain their model)")
    train.add_argument("--finetune-f3", action="store_true", help="Jointly train F3 and the adapter")
    train.add_argument(
        "--freeze-f3-epochs", type=int, default=0,
        help="With --finetune-f3, train the adapter alone for this many epochs before joint training",
    )
    train.add_argument(
        "--f3-window-batch-size", type=int, default=1,
        help="Maximum F3 windows per forward pass when fine-tuning (default: 1)",
    )
    train.add_argument("--f3-learning-rate", type=float, default=1e-6)
    train.add_argument(
        "--f3-compile", action=argparse.BooleanOptionalAction, default=True,
        help="Compile F3 CUDA forward/backward paths (default: enabled)",
    )
    train.add_argument(
        "--gradient-checkpointing", action="store_true",
        help="Recompute F3 and adapter activations to save memory (default: normal autograd)",
    )
    train.add_argument(
        "--data-workers", type=int, default=2,
        help="CPU prefetch threads per rank for F3 and fused CLIP; 0 disables prefetch",
    )
    train.add_argument(
        "--precompute-clip-cache", action="store_true",
        help="Populate the selected F3-CLIP train and validation caches before training",
    )
    train.add_argument("--f3-checkpoint", default=None, help="F3-only pilot checkpoint; trains a fresh adapter")
    train.add_argument(
        "--f3-preserve-aspect-ratio", action=argparse.BooleanOptionalAction, default=None,
        help="Resize F3 input uniformly to fit the field (default for new non-VGA F3 runs)",
    )
    train.add_argument("--f3-center-sensor", action="store_true")
    train.add_argument("--f3-polarity-features", action="store_true")
    train.add_argument("--f3-crop-sensor", action="store_true", help="Crop F3 features to the sensor region (required for F3)")
    train.add_argument("--f3-pool-mode", choices=("avg", "avgmax"), default=None,
                       help="Legacy option; F3 training uses unpooled features")
    train.add_argument(
        "--f3-reverse-time", action=argparse.BooleanOptionalAction, default=None,
        help="Encode F3 timestamps as 1 ms-binned age (default for new F3 runs)",
    )
    train.add_argument("--lm-model", default="nvidia/Nemotron-Labs-Diffusion-3B")
    train.add_argument("--window-ms", type=int, default=20)
    train.add_argument(
        "--max-windows", type=int, default=None,
        help="Maximum event windows (default: 3 for F3/CLIP runs, 5 for voxel)",
    )
    train.add_argument("--pool-size", type=int, default=None, help="Grid size for non-F3 backends (default: 8)")
    train.add_argument("--adapter-hidden-size", type=int, default=512)
    train.add_argument("--attention-heads", type=int, default=8)
    train.add_argument("--transformer-layers", type=int, default=2)
    train.add_argument("--adapter-variant", choices=("standard", "grounded", "resampler"), default=None,
                       help="F3 and CLIP training require the resampler")
    train.add_argument("--resampler-queries", type=int, default=128,
                       help="Number of language queries (F3 and CLIP training require 128)")
    train.add_argument(
        "--resampler-architecture", choices=("legacy", "conv_mlp", "spatial_downsample"), default=None,
        help="F3 resampler architecture (new runs require spatial_downsample)",
    )
    train.add_argument(
        "--resampler-cls-token", action=argparse.BooleanOptionalAction, default=None,
        help="Add a dedicated shared CLS query for classification (default off)",
    )
    train.add_argument(
        "--resampler-cls-to-lm", action=argparse.BooleanOptionalAction, default=None,
        help="Send CLS to the language model (default off)",
    )
    train.add_argument("--init-checkpoint", default=None, help="Initialize adapter weights from a checkpoint")
    train.add_argument(
        "--resize-spatial-embeddings", action="store_true",
        help="Interpolate F3 adapter spatial embeddings when warm-starting with a different pool size",
    )
    train.add_argument(
        "--grounding-loss-weight", type=float, default=None,
        help="Ranking-loss weight (default 0)",
    )
    train.add_argument("--grounding-margin", type=float, default=0.2)
    train.add_argument(
        "--event-class-loss-weight", type=float, default=None,
        help="Weak class loss weight (default 0)",
    )
    train.add_argument("--cache-dir", default="cache/f3")
    train.add_argument("--no-feature-cache", action="store_true")
    train.add_argument("--save-every-epoch", action="store_true")
    train.add_argument("--visualize-every-epoch", action="store_true")
    train.add_argument("--visualization-examples", type=int, default=3)
    train.add_argument("--visualization-max-new-tokens", type=int, default=64)
    train.add_argument("--output-dir", default=None)
    train.set_defaults(handler=None)

    semantic = commands.add_parser(
        "semantic-adapt", help="Train the F3 resampler and CLS classifier without Nemotron",
    )
    _add_dataset_arguments(semantic)
    semantic.add_argument("--test-jsonl", default="data/test.jsonl")
    semantic.add_argument("--test-count", type=int, default=100)
    semantic.add_argument("--train-limit", type=int, default=50_000)
    semantic.add_argument("--validation-limit", type=int, default=1_000)
    semantic.add_argument("--validation-fraction", type=float, default=0.05)
    semantic.add_argument("--validation-data-root", default=None)
    semantic.add_argument("--imagenet-synsets", default="datasets/imagenet_synsets.txt")
    semantic.add_argument(
        "--imagenet-synset-names", default="datasets/imagenet_synset_to_lemma.txt",
    )
    semantic.add_argument("--epochs", type=int, default=15)
    semantic.add_argument("--micro-batch-size", type=int, default=4)
    semantic.add_argument("--gradient-accumulation-steps", type=int, default=32)
    semantic.add_argument("--learning-rate", type=float, default=1e-4)
    semantic.add_argument("--f3-learning-rate", type=float, default=1e-5)
    semantic.add_argument("--freeze-f3-epochs", type=int, default=3)
    semantic.add_argument("--max-grad-norm", type=float, default=1.0)
    semantic.add_argument("--log-every", type=int, default=25)
    semantic.add_argument("--seed", type=int, default=42)
    semantic.add_argument("--device", default=None)
    semantic.add_argument(
        "--distributed", action="store_true",
        help="Use torchrun data parallelism across all assigned GPUs",
    )
    semantic.add_argument("--f3-compile", action=argparse.BooleanOptionalAction, default=True)
    semantic.add_argument("--f3-window-batch-size", type=int, default=1)
    semantic.add_argument("--data-workers", type=int, default=2)
    semantic.add_argument("--cache-dir", default="cache/f3",
                          help="Feature cache path (caching is disabled during semantic adaptation)")
    semantic.add_argument("--max-windows", type=int, default=3)
    semantic.add_argument("--window-ms", type=int, default=20)
    semantic.add_argument("--resampler-queries", type=int, default=128)
    semantic.add_argument("--adapter-hidden-size", type=int, default=512)
    semantic.add_argument("--attention-heads", type=int, default=8)
    semantic.add_argument("--transformer-layers", type=int, default=2)
    semantic.add_argument("--lm-hidden-size", type=int, default=3072,
                          help="Nemotron hidden dimension; no language model is loaded")
    semantic.add_argument("--save-every-epoch", action="store_true")
    semantic.add_argument("--visualize-every-epoch", action="store_true")
    semantic.add_argument("--visualization-examples", type=int, default=3)
    semantic.add_argument("--output-dir", required=True)
    semantic.set_defaults(handler=None)

    pretrain = commands.add_parser("pretrain-f3", help="Adapt F3 with future events or train a frozen-feature probe")
    _add_dataset_arguments(pretrain)
    pretrain.add_argument("--test-jsonl", default="data/test.jsonl")
    pretrain.add_argument("--test-count", type=int, default=100)
    pretrain.add_argument("--validation-data-root", default=None)
    pretrain.add_argument("--validation-limit", type=int, default=1000)
    pretrain.add_argument("--train-files", type=int, default=5000)
    pretrain.add_argument("--validation-files", type=int, default=128)
    pretrain.add_argument("--f3-model", default="640x480x20_patchff_ds1_small")
    pretrain.add_argument("--encoder-checkpoint", default=None)
    pretrain.add_argument("--objective", choices=("predictive", "joint", "probe"), default="predictive")
    labels = pretrain.add_mutually_exclusive_group()
    labels.add_argument("--class-labels", default=None, help="Checked CSV: event_data,class_id")
    labels.add_argument("--filename-class-labels", action="store_true", help="Opt in to weak synset labels from filenames")
    pretrain.add_argument("--class-loss-weight", type=float, default=0.001)
    pretrain.add_argument("--epochs", type=int, default=3)
    pretrain.add_argument("--learning-rate", type=float, default=1e-6)
    pretrain.add_argument("--head-learning-rate", type=float, default=1e-3)
    pretrain.add_argument("--accumulation-steps", type=int, default=8, help="Global event files per optimizer update")
    pretrain.add_argument("--micro-batch-size", type=int, default=1, help="Event files per GPU forward pass")
    pretrain.add_argument("--max-context-events", type=int, default=800000)
    pretrain.add_argument("--log-every", type=int, default=25)
    pretrain.add_argument("--seed", type=int, default=42)
    pretrain.add_argument("--device", default=None)
    pretrain.add_argument("--distributed", action="store_true")
    pretrain.add_argument("--output-dir", required=True)
    pretrain.set_defaults(handler=None)

    evaluate = commands.add_parser("evaluate", help="Generate answers and report latency/LLM scores")
    evaluate.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    evaluate.add_argument("--test-jsonl", default="data/test.jsonl")
    evaluate.add_argument("--test-count", type=int, default=100)
    evaluate.add_argument("--checkpoint", default="runs/f3_nemotron")
    evaluate.add_argument("--output-dir", default="runs/f3_nemotron/evaluation")
    evaluate.add_argument("--device", default=None)
    evaluate.add_argument("--max-new-tokens", type=int, default=128)
    evaluate.add_argument(
        "--generation-mode", choices=("autoregressive", "diffusion"), default=None,
        help="Override the checkpoint's decoding mode; joint checkpoints default to diffusion",
    )
    evaluate.add_argument(
        "--diffusion-block-size", type=int, default=None,
        help="Decoding block size (default: checkpoint training block size, otherwise 32)",
    )
    evaluate.add_argument(
        "--diffusion-steps", type=int, default=None,
        help="Maximum denoising iterations per block; final iteration resolves all masks (default: block size)",
    )
    evaluate.add_argument("--diffusion-confidence-threshold", type=float, default=0.9)
    evaluate.add_argument(
        "--diffusion-seeding", choices=("auto", "ar", "none"), default="auto",
        help="First-token seeding: auto uses none for block-trained checkpoints, otherwise ar",
    )
    evaluate.add_argument("--cache-dir", default="cache/f3")
    evaluate.add_argument(
        "--use-feature-cache",
        action="store_true",
        help="Reuse cached F3 features (latency will not measure raw event processing)",
    )
    evaluate.add_argument("--score", action="store_true")
    evaluate.add_argument("--scorer-model", default=None)
    evaluate.add_argument("--scorer-base-url", default=None)
    evaluate.add_argument("--scorer-timeout", type=float, default=60)
    evaluate.set_defaults(handler=None)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "train":
        from event_llm.train import run_training

        run_training(args)
        return
    if args.command == "semantic-adapt":
        from event_llm.train import run_semantic_adaptation

        run_semantic_adaptation(args)
        return
    if args.command == "pretrain-f3":
        from event_llm.f3_pretrain import run_pretraining

        run_pretraining(args)
        return
    if args.command == "evaluate":
        from event_llm.evaluate import run_evaluation

        run_evaluation(args)
        return
    if args.command == "review":
        from event_llm.review import run_review

        run_review(args)
        return
    args.handler(args)


if __name__ == "__main__":
    main()

