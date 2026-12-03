from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from event_llm.data import (
    DEFAULT_F3_SENSOR_SIZE,
    Example,
    event_class_id,
    load_eventgpt_examples,
    read_reviewed_examples,
    select_train_validation_examples,
)
from event_llm.baselines import build_adapter, build_extractor, load_finetuned_f3
from event_llm.models import (
    DEFAULT_F3_MODEL,
    LEGACY_F3_MODEL,
    FeatureCache,
    F3FeatureExtractor,
    GroundedEventAdapter,
    NemotronLanguageModel,
    ResamplerEventAdapter,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_checkpoint(
    output_dir: Path,
    adapter: torch.nn.Module,
    config: dict[str, Any],
    epoch: int,
    validation_loss: float | None,
    f3_model: torch.nn.Module | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_tmp = output_dir / "adapter.pt.tmp"
    torch.save(adapter.state_dict(), state_tmp)
    state_tmp.replace(output_dir / "adapter.pt")
    if f3_model is not None:
        f3_tmp = output_dir / "f3.pt.tmp"
        torch.save(f3_model.state_dict(), f3_tmp)
        f3_tmp.replace(output_dir / "f3.pt")
        config = {
            **config,
            "f3_checkpoint_sha256": hashlib.sha256((output_dir / "f3.pt").read_bytes()).hexdigest(),
        }
    config_payload = {
        **config,
        "epoch": epoch,
        "validation_loss": validation_loss,
    }
    config_tmp = output_dir / "config.json.tmp"
    config_tmp.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    config_tmp.replace(output_dir / "config.json")


def _batch_loss(
    examples: list[Example],
    feature_cache: FeatureCache,
    language_model: NemotronLanguageModel,
    adapter: torch.nn.Module,
    mode: str,
    grounding_loss_weight: float = 0.0,
    grounding_margin: float = 0.1,
    event_class_loss_weight: float = 0.0,
    event_class_indices: dict[str, int] | None = None,
) -> torch.Tensor:
    get_many = getattr(feature_cache, "get_many", None)
    items = get_many(examples) if get_many is not None else [feature_cache.get(example) for example in examples]
    features = torch.stack([item[0] for item in items])
    masks = torch.stack([item[1] for item in items])
    questions = [example.question for example in examples]
    answers = [example.answer for example in examples]
    event_encoding = None
    class_loss = None
    if event_class_loss_weight:
        if not isinstance(adapter, (GroundedEventAdapter, ResamplerEventAdapter)) or not event_class_indices:
            raise ValueError("Event class loss requires a classification-capable adapter and class indices")
        labels = [event_class_indices.get(event_class_id(example.event_data), -1) for example in examples]
        targets = torch.tensor(labels, device=language_model.device, dtype=torch.long)
        labeled = targets >= 0
        if labeled.any():
            embeddings, event_mask, logits = adapter.forward_with_classification(
                features.to(language_model.device, dtype=torch.float32), masks.to(language_model.device)
            )
            event_encoding = (embeddings, event_mask)
            class_loss = F.cross_entropy(logits[labeled], targets[labeled], reduction="sum")
    encoding_args = {"event_encoding": event_encoding} if event_encoding is not None else {}
    if len(examples) == 1:
        loss_fn = language_model.diffusion_loss if mode == "diffusion" else language_model.loss
        loss = loss_fn(adapter, *items[0], questions[0], answers[0], **encoding_args)
    elif mode != "autoregressive":
        raise ValueError("Micro-batches larger than one require autoregressive mode")
    elif not grounding_loss_weight:
        loss = language_model.batch_loss(adapter, features, masks, questions, answers, **encoding_args)
    else:
        def valid_pair(first: Example, second: Example) -> bool:
            if first.event_data.removeprefix("event_npy/") == second.event_data.removeprefix("event_npy/"):
                return False
            if first.answer.strip().casefold() == second.answer.strip().casefold():
                return False
            class_id = event_class_id(first.event_data)
            if class_id and class_id == event_class_id(second.event_data):
                return False
            if first.question.strip().casefold() == second.question.strip().casefold():
                a = Counter(re.findall(r"\w+", first.answer.casefold()))
                b = Counter(re.findall(r"\w+", second.answer.casefold()))
                total = sum(a.values()) + sum(b.values())
                if total and 2 * sum((a & b).values()) / total >= 0.8:
                    return False
            return True

        valid = torch.tensor(
            [
                valid_pair(example, examples[i - 1])
                for i, example in enumerate(examples)
            ],
            device=language_model.device,
            dtype=torch.bool,
        )
        if not valid.any():
            loss = language_model.batch_loss(adapter, features, masks, questions, answers, **encoding_args)
        else:
            losses = language_model.batch_losses(
                adapter,
                features,
                masks,
                questions,
                answers,
                pair_event_roll=True,
                **encoding_args,
            )
            matched, mismatched = losses.chunk(2)
            ranking = F.relu(grounding_margin + matched[valid] - mismatched[valid]).mean()
            loss = matched.mean() + grounding_loss_weight * ranking
    if class_loss is not None:
        loss = loss + event_class_loss_weight * class_loss / len(examples)
    return loss


def _initialize_adapter(
    adapter: torch.nn.Module, config: dict[str, Any], checkpoint: Path, test_hash: str
) -> None:
    source = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    keys = (
        "lm_hidden_size", "max_windows",
        "adapter_hidden_size", "attention_heads", "transformer_layers",
        "backend", "f3_model", "window_ms", "lm_model", "mode",
    )
    for key in keys:
        if source.get(key) != config.get(key):
            raise ValueError(f"Initial checkpoint {key} does not match the requested configuration")
    if source.get("test_sha256") != test_hash:
        raise ValueError("Initial checkpoint was not trained with the same fixed test set")
    source_pool, target_pool = source["pool_size"], config["pool_size"]
    resize_spatial = source_pool != target_pool
    if resize_spatial and not config.get("resize_spatial_embeddings", False):
        raise ValueError("Initial checkpoint pool_size differs; enable spatial embedding resizing")
    source_polarity = source.get("f3_polarity_features", False)
    target_polarity = config.get("f3_polarity_features", False)
    expand_polarity = (
        not source_polarity and target_polarity
        and config["feature_dim"] == source["feature_dim"] + 2
    )
    if source["feature_dim"] != config["feature_dim"] and not expand_polarity:
        raise ValueError("Initial checkpoint feature_dim does not match the requested configuration")
    if source_polarity != target_polarity and not expand_polarity:
        raise ValueError("Initial checkpoint polarity features do not match")
    source_variant = source.get("adapter_variant", "standard")
    target_variant = config.get("adapter_variant", "standard")
    if source_variant != target_variant and (source_variant, target_variant) != ("standard", "grounded"):
        raise ValueError("Incompatible initial and requested adapter variants")
    if target_variant == "resampler" and source.get("resampler_queries", 128) != config.get("resampler_queries", 128):
        raise ValueError("Initial checkpoint resampler query count does not match")
    if target_variant == "resampler" and (
        source.get("resampler_architecture", "legacy")
        != config.get("resampler_architecture", "legacy")
    ):
        raise ValueError("Initial checkpoint resampler architecture does not match; use a fresh adapter")
    source_classes = source.get("event_class_names", [])
    target_classes = config.get("event_class_names", [])
    if source_classes and source_classes != target_classes:
        raise ValueError("Initial checkpoint event class vocabulary does not match")
    if source_classes and target_variant == "resampler" and (
        source.get("resampler_classifier_input", "projected")
        != config.get("resampler_classifier_input", "projected")
    ):
        raise ValueError("Initial checkpoint resampler classifier input does not match")
    state = torch.load(checkpoint / "adapter.pt", map_location="cpu", weights_only=True)
    if resize_spatial:
        hidden_size = config["adapter_hidden_size"]
        embeddings = [("spatial_embedding", 1)]
        if target_variant != "resampler":
            embeddings.append(("position_embedding", config["max_windows"]))
        for key, windows in embeddings:
            embedding = state[key].reshape(windows, source_pool, source_pool, hidden_size)
            embedding = F.interpolate(
                embedding.permute(0, 3, 1, 2), size=(target_pool, target_pool),
                mode="bilinear", align_corners=False,
            )
            state[key] = embedding.permute(0, 2, 3, 1).reshape(1, windows * target_pool**2, hidden_size)
    if expand_polarity:
        for key in ("input_projection.weight", "input_projection.0.weight", "visual_skip.weight"):
            if key in state:
                state[key] = F.pad(state[key], (0, 2))
        if "spatial_encoder.0.weight" in state:
            state["spatial_encoder.0.weight"] = F.pad(state["spatial_encoder.0.weight"], (0, 0, 0, 0, 0, 2))
    missing, unexpected = adapter.load_state_dict(state, strict=False)
    expected_missing = {"visual_skip.weight"} if source_variant != target_variant else set()
    if target_classes and not source_classes:
        expected_missing.update({"event_classifier.weight", "event_classifier.bias"})
    if set(missing) != expected_missing or unexpected:
        raise ValueError(f"Initial adapter has incompatible weights: missing={missing}, unexpected={unexpected}")


def _log_progress(
    handle: Any,
    rank: int,
    world_size: int,
    device: torch.device,
    epoch: int,
    phase: str,
    completed: int,
    total: int,
    losses: list[float],
    started: float,
) -> None:
    totals = torch.tensor([sum(losses), len(losses)], device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    if rank != 0:
        return
    elapsed = time.perf_counter() - started
    record = {
        "epoch": epoch,
        "phase": phase,
        "completed_examples": completed,
        "total_examples": total,
        "mean_loss": (totals[0] / totals[1]).item(),
        "elapsed_seconds": elapsed,
        "estimated_remaining_seconds": elapsed * (total - completed) / completed,
        "rank0_gpu_allocated_gib": (
            torch.cuda.memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "rank0_gpu_reserved_gib": (
            torch.cuda.memory_reserved(device) / 1024**3 if device.type == "cuda" else None
        ),
    }
    assert handle is not None
    handle.write(json.dumps(record) + "\n")
    handle.flush()
    print(
        f"epoch={epoch} phase={phase} examples={completed}/{total} "
        f"loss={record['mean_loss']:.4f} elapsed={elapsed:.1f}s "
        f"eta={record['estimated_remaining_seconds']:.1f}s "
        f"rank0_gpu_reserved_gib={record['rank0_gpu_reserved_gib']}",
        flush=True,
    )


def run_training(args: Any) -> None:
    if not args.distributed:
        device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        _run_training(args, device, rank=0, world_size=1)
        return
    if args.device is not None:
        raise ValueError("Do not pass --device with --distributed; torchrun assigns GPUs")
    if not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
        raise ValueError("--distributed requires CUDA and a torchrun launch")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    try:
        _run_training(
            args, torch.device("cuda", local_rank), dist.get_rank(), dist.get_world_size()
        )
    finally:
        dist.destroy_process_group()


def _run_training(args: Any, device: torch.device, rank: int, world_size: int) -> None:
    default_grounding = args.backend == "f3" and args.mode == "autoregressive"
    if args.micro_batch_size is None:
        args.micro_batch_size = 2 if default_grounding else 1
    if args.grounding_loss_weight is None:
        args.grounding_loss_weight = 0.2 if default_grounding else 0.0
    if args.event_class_loss_weight is None:
        args.event_class_loss_weight = 0.1 if default_grounding else 0.0
    if args.adapter_variant is None:
        args.adapter_variant = "resampler" if args.backend == "f3" else "standard"
    if args.backend == "f3" and args.pool_size is not None and not getattr(args, "_f3_pool_size_defaulted", False):
        raise ValueError("--pool-size does not apply to unpooled F3 features")
    if args.pool_size is None:
        args.pool_size = 24 if args.backend == "f3" else 8
        args._f3_pool_size_defaulted = args.backend == "f3"
    if args.f3_pool_mode is None:
        args.f3_pool_mode = "none" if args.backend == "f3" else "avg"
    if args.backend == "f3":
        if args.adapter_variant != "resampler":
            raise ValueError("F3 training requires the resampler adapter")
        if args.f3_polarity_features:
            raise ValueError("Unpooled F3 features do not support polarity-count maps")
        if args.f3_pool_mode != "none":
            raise ValueError("--f3-pool-mode does not apply to unpooled F3 features")
        args.f3_crop_sensor = True
    if (args.epochs <= 0 or args.gradient_accumulation_steps <= 0
            or args.micro_batch_size <= 0 or args.log_every <= 0 or args.pool_size <= 0):
        raise ValueError("epochs, gradient accumulation, micro-batch size, log interval, and pool size must be positive")
    if args.mode == "diffusion" and args.backend != "f3":
        raise ValueError("The diffusion comparison uses the F3 encoder")
    if args.mode == "diffusion" and args.micro_batch_size != 1:
        raise ValueError("Diffusion mode requires --micro-batch-size 1")
    if not math.isfinite(args.grounding_loss_weight) or args.grounding_loss_weight < 0:
        raise ValueError("grounding loss weight must be finite and non-negative")
    if not math.isfinite(args.grounding_margin) or args.grounding_margin < 0:
        raise ValueError("grounding margin must be finite and non-negative")
    if not math.isfinite(args.event_class_loss_weight) or args.event_class_loss_weight < 0:
        raise ValueError("event class loss weight must be finite and non-negative")
    if args.grounding_loss_weight and (args.mode != "autoregressive" or args.micro_batch_size < 2):
        raise ValueError(
            "Grounding loss requires autoregressive mode and micro-batch-size at least 2; "
            "use --grounding-loss-weight 0 to disable it"
        )
    if args.grounding_loss_weight and args.gradient_accumulation_steps < 2 * world_size:
        raise ValueError("Grounding loss requires at least two examples per rank in each full accumulation group")
    if args.adapter_variant != "standard" and args.backend != "f3":
        raise ValueError("The selected adapter variant requires the F3 backend")
    if args.resampler_queries <= 0:
        raise ValueError("resampler-queries must be positive")
    if args.backend != "f3" and (
        args.f3_preserve_aspect_ratio or args.f3_polarity_features or args.f3_reverse_time
        or args.f3_center_sensor or args.f3_checkpoint or args.f3_crop_sensor or args.f3_pool_mode != "avg"
    ):
        raise ValueError("F3 preprocessing options require the F3 backend")
    if args.f3_checkpoint and args.init_checkpoint:
        raise ValueError("Use --f3-checkpoint with a fresh adapter, not --init-checkpoint")
    if args.f3_center_sensor and args.f3_preserve_aspect_ratio:
        raise ValueError("Sensor centering and aspect-ratio scaling are mutually exclusive")
    if args.resize_spatial_embeddings and (args.backend != "f3" or not args.init_checkpoint):
        raise ValueError("Spatial embedding resizing requires an initial F3 checkpoint")
    if args.event_class_loss_weight and (
        args.adapter_variant not in ("grounded", "resampler") or args.mode != "autoregressive"
    ):
        raise ValueError("Event class loss requires a grounded or resampler adapter in autoregressive mode")
    if args.finetune_f3 and (args.backend != "f3" or args.mode != "autoregressive"):
        raise ValueError("F3 fine-tuning requires the F3 backend and autoregressive mode")
    if args.freeze_f3_epochs < 0:
        raise ValueError("freeze-f3-epochs must be non-negative")
    if args.freeze_f3_epochs and not args.finetune_f3:
        raise ValueError("--freeze-f3-epochs requires --finetune-f3")
    if args.freeze_f3_epochs >= args.epochs and args.freeze_f3_epochs:
        raise ValueError("freeze-f3-epochs must be smaller than epochs so joint training can occur")
    if args.f3_window_batch_size <= 0:
        raise ValueError("F3 window batch size must be positive")
    if args.data_workers < 0:
        raise ValueError("Data workers must be non-negative")
    if args.f3_window_batch_size > 1 and not args.finetune_f3:
        raise ValueError("F3 window batching requires --finetune-f3")
    if not math.isfinite(args.f3_learning_rate) or args.f3_learning_rate <= 0:
        raise ValueError("F3 learning rate must be finite and positive")
    _set_seed(args.seed)
    data_root = Path(args.data_root)
    annotation_file = Path(args.annotations)
    test_file = Path(args.test_jsonl)
    if not annotation_file.is_file():
        raise FileNotFoundError(f"EventGPT annotation JSON was not found: {annotation_file}")
    if not test_file.is_file():
        raise FileNotFoundError(
            f"Reviewed test JSONL was not found: {test_file}. "
            "Run prepare-review, manually label the CSV, then import-review."
        )

    examples = load_eventgpt_examples(annotation_file)
    test_examples = read_reviewed_examples(test_file, expected_count=args.test_count)
    split = None
    if rank == 0:
        split = select_train_validation_examples(
            examples,
            test_examples,
            data_root,
            train_count=args.train_limit,
            validation_count=args.validation_limit,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            validation_data_root=Path(args.validation_data_root) if args.validation_data_root else None,
        )
    if world_size > 1:
        shared_split = [split]
        dist.broadcast_object_list(shared_split, src=0, device=device)
        split = shared_split[0]
    if split is None:
        raise RuntimeError("Training split was not distributed")
    train_examples, validation_examples, missing_count = split
    if missing_count and rank == 0:
        print(
            f"Skipped {missing_count} annotation rows whose event files are not yet "
            "downloaded; the requested train/validation counts were still available."
        )
    if rank == 0:
        print(
            f"Training examples: {len(train_examples)}; "
            f"validation examples: {len(validation_examples)}; "
            f"fixed test examples: {len(test_examples)}",
            flush=True,
        )
        print("Initializing event encoder, language model, and feature cache...", flush=True)
    source_config = {}
    if args.init_checkpoint:
        source_config = json.loads(
            (Path(args.init_checkpoint) / "config.json").read_text(encoding="utf-8")
        )
    if args.max_windows is None:
        args.max_windows = (
            source_config["max_windows"] if args.init_checkpoint
            else 3 if args.backend == "f3" else 5
        )
    if args.max_windows <= 0:
        raise ValueError("max-windows must be positive")
    encoder_config = {}
    if args.f3_checkpoint:
        encoder_config = json.loads((Path(args.f3_checkpoint) / "config.json").read_text())
    if args.f3_model is None:
        args.f3_model = (
            source_config.get("f3_model", LEGACY_F3_MODEL) if args.init_checkpoint
            else encoder_config.get("f3_model", DEFAULT_F3_MODEL)
        )
    resampler_architecture = args.resampler_architecture
    if resampler_architecture is None:
        resampler_architecture = (
            source_config.get("resampler_architecture", "legacy")
            if args.init_checkpoint else "spatial_downsample"
        )
    if args.backend == "f3" and resampler_architecture != "spatial_downsample":
        raise ValueError("F3 training requires the spatial_downsample architecture and a fresh compatible checkpoint")
    reverse_time = args.f3_reverse_time
    if reverse_time is None:
        reverse_time = (
            source_config.get("f3_reverse_time", False)
            if args.init_checkpoint and args.backend == "f3" else args.backend == "f3"
        )
    preserve_aspect_ratio = args.f3_preserve_aspect_ratio
    if preserve_aspect_ratio is None:
        if args.f3_center_sensor or args.f3_checkpoint:
            preserve_aspect_ratio = False
        elif args.init_checkpoint and args.backend == "f3":
            preserve_aspect_ratio = source_config.get("f3_preserve_aspect_ratio", False)
        else:
            preserve_aspect_ratio = args.backend == "f3" and args.f3_model != DEFAULT_F3_MODEL
    extractor_config = {
        "backend": args.backend,
        "f3_model": args.f3_model,
        "f3_compile": args.f3_compile,
        "gradient_checkpointing": args.gradient_checkpointing,
        "clip_model": args.clip_model,
        "window_ms": args.window_ms,
        "max_windows": args.max_windows,
        "pool_size": args.pool_size,
        "f3_preserve_aspect_ratio": preserve_aspect_ratio,
        "f3_polarity_features": args.f3_polarity_features,
        "f3_crop_sensor": args.f3_crop_sensor,
        "f3_pool_mode": args.f3_pool_mode,
        "f3_raw_features": args.backend == "f3",
        "f3_input_size": [640, 480] if args.backend == "f3" else None,
        "f3_reverse_time": reverse_time,
        "f3_center_sensor": args.f3_center_sensor,
        "f3_sensor_size": (
            source_config.get("f3_sensor_size") if args.init_checkpoint
            else list(DEFAULT_F3_SENSOR_SIZE) if args.backend == "f3" else None
        ),
    }
    if args.f3_checkpoint:
        if args.f3_reverse_time is False:
            raise ValueError("Adapted F3 requires reverse-time encoding")
        if encoder_config.get("stage") != "f3-pretraining" or not encoder_config.get("f3_adapted"):
            raise ValueError("--f3-checkpoint requires an adapted F3-only checkpoint")
        if (encoder_config["f3_model"] != args.f3_model
                or encoder_config["window_ms"] != args.window_ms):
            raise ValueError("F3-only checkpoint model and window duration must match training")
        if encoder_config["test_sha256"] != hashlib.sha256(test_file.read_bytes()).hexdigest():
            raise ValueError("F3-only checkpoint used a different fixed test set")
        validation_digest = hashlib.sha256(json.dumps([e.id for e in validation_examples]).encode()).hexdigest()
        if encoder_config["validation_ids_sha256"] != validation_digest:
            raise ValueError("F3-only checkpoint used a different validation split")
        if args.f3_preserve_aspect_ratio:
            raise ValueError("Adapted F3 requires sensor centering, not aspect-ratio scaling")
        extractor_config.update(
            f3_reverse_time=True, f3_center_sensor=True,
            f3_sensor_size=encoder_config.get("f3_sensor_size"),
        )
    extractor = build_extractor(extractor_config, device)
    if isinstance(extractor, F3FeatureExtractor):
        extractor.keep_features_on_device = True
    if args.f3_checkpoint:
        load_finetuned_f3(extractor, encoder_config, Path(args.f3_checkpoint))
    if args.init_checkpoint:
        load_finetuned_f3(extractor, source_config, Path(args.init_checkpoint))
    f3_finetuned = args.finetune_f3 or source_config.get("f3_finetuned", False)
    f3_adapted = bool(args.f3_checkpoint) or source_config.get("f3_adapted", False)
    if source_config.get("f3_adapted", False):
        for key in ("f3_reverse_time", "f3_center_sensor"):
            if source_config.get(key, False) != extractor_config.get(key, False):
                raise ValueError(f"Adapted F3 warm start requires matching {key}")
    if args.finetune_f3:
        if not isinstance(extractor, F3FeatureExtractor):
            raise ValueError("F3 fine-tuning requires an F3 extractor")
        if not args.freeze_f3_epochs:
            extractor.enable_training()
        if rank == 0 and not args.freeze_f3_epochs:
            print("F3 fine-tuning enabled; feature caching is disabled.", flush=True)
        elif rank == 0:
            print(f"F3 frozen for {args.freeze_f3_epochs} epochs; feature caching is disabled.", flush=True)
    cache_enabled = not args.no_feature_cache and not f3_finetuned and args.backend != "f3"
    if args.backend == "f3" and not args.finetune_f3 and rank == 0:
        print("Raw F3 feature caching is disabled to avoid large disk usage.", flush=True)
    feature_cache = FeatureCache(
        extractor,
        data_root,
        Path(args.cache_dir),
        enabled=cache_enabled,
    )
    feature_cache.window_batch_size = args.f3_window_batch_size if not args.freeze_f3_epochs else 1
    validation_cache = feature_cache
    if args.validation_data_root:
        validation_cache = FeatureCache(
            extractor,
            Path(args.validation_data_root),
            Path(args.cache_dir),
            enabled=cache_enabled,
        )
        validation_cache.window_batch_size = feature_cache.window_batch_size
    language_model = NemotronLanguageModel(args.lm_model, device=device)

    with torch.no_grad():
        first_features, _ = feature_cache.get(train_examples[0])
    feature_dim = int(first_features.shape[-1])
    del first_features
    if args.event_class_loss_weight:
        event_class_names = sorted({event_class_id(example.event_data) for example in train_examples} - {""})
    elif args.init_checkpoint:
        event_class_names = source_config.get("event_class_names", [])
    else:
        event_class_names = []
    if args.event_class_loss_weight and len(event_class_names) < 2:
        raise ValueError("Event class loss requires at least two labeled training classes")
    event_class_indices = {name: index for index, name in enumerate(event_class_names)}
    if args.event_class_loss_weight and rank == 0:
        labeled = sum(bool(event_class_id(example.event_data)) for example in train_examples)
        print(f"Event class supervision: {labeled}/{len(train_examples)} examples, "
              f"{len(event_class_names)} classes", flush=True)
    adapter_config = {
        "feature_dim": feature_dim,
        "lm_hidden_size": language_model.hidden_size,
        "max_windows": args.max_windows,
        "pool_size": args.pool_size,
        "adapter_hidden_size": args.adapter_hidden_size,
        "attention_heads": args.attention_heads,
        "transformer_layers": args.transformer_layers,
        "adapter_variant": args.adapter_variant,
        "resampler_queries": args.resampler_queries,
        "resampler_architecture": resampler_architecture,
        "resampler_classifier_input": (
            source_config.get("resampler_classifier_input", "projected")
            if source_config.get("event_class_names") else "latent"
        ),
        "event_class_names": event_class_names,
    }
    adapter = build_adapter({**extractor_config, **adapter_config}).to(device)
    default_dir = f"runs/{args.backend}_nemotron"
    if args.mode == "diffusion":
        default_dir += "_diffusion"
    output_dir = Path(args.output_dir or default_dir)
    if args.init_checkpoint:
        if Path(args.init_checkpoint).resolve() == output_dir.resolve():
            raise ValueError("Use a different output directory from the initial checkpoint")
        _initialize_adapter(
            adapter,
            {**extractor_config, **adapter_config, "lm_model": args.lm_model, "mode": args.mode,
             "resize_spatial_embeddings": args.resize_spatial_embeddings},
            Path(args.init_checkpoint),
            hashlib.sha256(test_file.read_bytes()).hexdigest(),
        )
    f3_model = extractor.model if (f3_finetuned or f3_adapted) and isinstance(extractor, F3FeatureExtractor) else None
    f3_parameters = [p for p in f3_model.parameters() if p.requires_grad] if args.finetune_f3 else []
    trainable_parameters = list(adapter.parameters()) + f3_parameters
    if world_size > 1:
        for parameter in trainable_parameters:
            dist.broadcast(parameter.data, src=0)
    parameter_groups = [{"params": list(adapter.parameters()), "lr": args.learning_rate}]
    if f3_parameters:
        parameter_groups.append({"params": f3_parameters, "lr": args.f3_learning_rate})
    optimizer = torch.optim.AdamW(parameter_groups)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "train_metrics.jsonl"
    progress_file = output_dir / "progress.jsonl"
    best_validation_loss = float("inf")
    model_config = {
        **adapter_config,
        **extractor_config,
        "lm_model": args.lm_model,
        "seed": args.seed,
        "train_limit": args.train_limit,
        "validation_limit": args.validation_limit,
        "validation_fraction": args.validation_fraction,
        "validation_data_root": args.validation_data_root,
        "epochs": args.epochs,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "micro_batch_size": args.micro_batch_size,
        "data_workers": args.data_workers,
        "learning_rate": args.learning_rate,
        "finetune_f3": args.finetune_f3,
        "freeze_f3_epochs": args.freeze_f3_epochs,
        "f3_window_batch_size": args.f3_window_batch_size,
        "f3_finetuned": f3_finetuned,
        "f3_adapted": f3_adapted,
        "f3_checkpoint_sha256": getattr(extractor, "checkpoint_identity", "") if f3_adapted else None,
        "f3_checkpoint": args.f3_checkpoint,
        "f3_learning_rate": args.f3_learning_rate if args.finetune_f3 else None,
        "grounding_loss_weight": args.grounding_loss_weight,
        "grounding_margin": args.grounding_margin,
        "event_class_loss_weight": args.event_class_loss_weight,
        "init_checkpoint": args.init_checkpoint,
        "resize_spatial_embeddings": args.resize_spatial_embeddings,
        "max_grad_norm": args.max_grad_norm,
        "mode": args.mode,
        "world_size": world_size,
        "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "train_ids_sha256": hashlib.sha256(
            json.dumps([example.id for example in train_examples]).encode("utf-8")
        ).hexdigest(),
        "validation_ids_sha256": hashlib.sha256(
            json.dumps([example.id for example in validation_examples]).encode("utf-8")
        ).hexdigest(),
    }
    metrics_context = metrics_file.open("w", encoding="utf-8") if rank == 0 else nullcontext(None)
    progress_context = progress_file.open("w", encoding="utf-8") if rank == 0 else nullcontext(None)
    with metrics_context as metrics_handle, progress_context as progress_handle, ExitStack() as prefetch_context:
        for epoch in range(1, args.epochs + 1):
            if world_size > 1:
                dist.barrier()
            if args.finetune_f3 and args.freeze_f3_epochs and epoch == args.freeze_f3_epochs + 1:
                extractor.enable_training()
                f3_parameters = [p for p in extractor.model.parameters() if p.requires_grad]
                if world_size > 1:
                    for parameter in f3_parameters:
                        dist.broadcast(parameter.data, src=0)
                optimizer.add_param_group({"params": f3_parameters, "lr": args.f3_learning_rate})
                trainable_parameters.extend(f3_parameters)
                feature_cache.window_batch_size = args.f3_window_batch_size
                validation_cache.window_batch_size = args.f3_window_batch_size
                if rank == 0:
                    print(f"Epoch {epoch}: F3 unfrozen; joint training started.", flush=True)
            epoch_started = time.perf_counter()
            adapter.train()
            shuffled = list(train_examples)
            random.Random(args.seed + epoch).shuffle(shuffled)
            train_losses: list[float] = []
            prefetch = getattr(feature_cache, "prefetch", None)
            if prefetch is not None:
                local_examples = (
                    example
                    for start in range(0, len(shuffled), args.gradient_accumulation_steps)
                    for example in shuffled[start:start + args.gradient_accumulation_steps][rank::world_size]
                )
                prefetch_context.enter_context(prefetch(local_examples, args.data_workers))

            for group_start in range(0, len(shuffled), args.gradient_accumulation_steps):
                group = shuffled[
                    group_start : group_start + args.gradient_accumulation_steps
                ]
                optimizer.zero_grad(set_to_none=True)
                local_group = group[rank::world_size]
                for batch_start in range(0, len(local_group), args.micro_batch_size):
                    batch = local_group[batch_start:batch_start + args.micro_batch_size]
                    loss = _batch_loss(
                        batch, feature_cache, language_model, adapter, args.mode,
                        args.grounding_loss_weight, args.grounding_margin,
                        args.event_class_loss_weight, event_class_indices,
                    )
                    (loss * (len(batch) / len(group))).backward()
                    train_losses.extend([float(loss.detach().item())] * len(batch))
                if world_size > 1:
                    gradients = []
                    for parameter in trainable_parameters:
                        if parameter.grad is None:
                            parameter.grad = torch.zeros_like(parameter)
                        gradients.append(parameter.grad)
                    flattened = torch.cat([gradient.reshape(-1) for gradient in gradients])
                    dist.all_reduce(flattened, op=dist.ReduceOp.SUM)
                    offset = 0
                    for gradient in gradients:
                        size = gradient.numel()
                        gradient.copy_(flattened[offset : offset + size].view_as(gradient))
                        offset += size
                torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
                optimizer.step()
                completed = group_start + len(group)
                step = group_start // args.gradient_accumulation_steps + 1
                if step == 1 or step % args.log_every == 0 or completed == len(shuffled):
                    _log_progress(
                        progress_handle, rank, world_size, device, epoch, "train",
                        completed, len(shuffled), train_losses, epoch_started,
                    )

            prefetch_context.close()
            validation_loss: float | None = None
            if validation_examples:
                adapter.eval()
                validation_losses: list[float] = []
                validation_started = time.perf_counter()
                validation_group_size = args.micro_batch_size * world_size
                prefetch = getattr(validation_cache, "prefetch", None)
                if prefetch is not None:
                    prefetch_context.enter_context(prefetch(validation_examples[rank::world_size], args.data_workers))
                with torch.no_grad():
                    for start in range(0, len(validation_examples), validation_group_size):
                        group = validation_examples[start:start + validation_group_size]
                        batch = group[rank::world_size]
                        if batch:
                            loss = _batch_loss(batch, validation_cache, language_model, adapter, args.mode)
                            validation_losses.extend([float(loss.item())] * len(batch))
                        completed = start + len(group)
                        step = start // validation_group_size + 1
                        if step == 1 or step % args.log_every == 0 or completed == len(validation_examples):
                            _log_progress(
                                progress_handle, rank, world_size, device, epoch, "validation",
                                completed, len(validation_examples), validation_losses, validation_started,
                            )
                prefetch_context.close()
                totals = torch.tensor(
                    [sum(validation_losses), len(validation_losses)], device=device, dtype=torch.float64
                )
                if world_size > 1:
                    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
                validation_loss = (totals[0] / totals[1]).item()

            totals = torch.tensor(
                [sum(train_losses), len(train_losses)], device=device, dtype=torch.float64
            )
            if world_size > 1:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            mean_train_loss = (totals[0] / totals[1]).item()
            elapsed = time.perf_counter() - epoch_started
            record = {
                "epoch": epoch,
                "training_phase": (
                    "joint" if args.finetune_f3 and epoch > args.freeze_f3_epochs
                    else "adapter"
                ),
                "train_loss": mean_train_loss,
                "validation_loss": validation_loss,
                "elapsed_seconds": elapsed,
            }
            if rank == 0:
                assert metrics_handle is not None
                metrics_handle.write(json.dumps(record) + "\n")
                metrics_handle.flush()
                print(
                    f"epoch={epoch} train_loss={mean_train_loss:.4f} "
                    f"validation_loss={validation_loss if validation_loss is not None else 'n/a'} "
                    f"seconds={elapsed:.1f}"
                )

            is_best = validation_loss is None or validation_loss < best_validation_loss
            if is_best and rank == 0:
                best_validation_loss = (
                    validation_loss if validation_loss is not None else float("inf")
                )
                _save_checkpoint(
                    output_dir,
                    adapter,
                    {
                        **model_config,
                        "training_phase": record["training_phase"],
                        "f3_finetuned": bool(source_config.get("f3_finetuned", False))
                        or record["training_phase"] == "joint",
                    },
                    epoch,
                    validation_loss,
                    f3_model if (
                        f3_adapted or source_config.get("f3_finetuned", False)
                        or record["training_phase"] == "joint"
                    ) else None,
                )

    if rank == 0:
        print(f"Saved adapter checkpoint to {output_dir / 'adapter.pt'}")

