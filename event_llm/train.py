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
    load_imagenet_synsets,
    load_imagenet_synset_names,
    load_eventgpt_examples,
    read_reviewed_examples,
    resolve_event_path,
    select_train_validation_examples,
)
from event_llm.baselines import (
    CLIPFeatureCache, EventVoxelExtractor, F3CLIPFeatureCache, F3CLIPFeatureExtractor, build_adapter, build_extractor,
    load_finetuned_f3,
)
from event_llm.models import (
    DEFAULT_F3_MODEL,
    DEFAULT_LM_MODEL,
    LEGACY_F3_MODEL,
    FeatureCache,
    F3FeatureExtractor,
    GroundedEventAdapter,
    NemotronLanguageModel,
    ResamplerEventAdapter,
    move_feature_tensor,
    stack_feature_tensors,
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


def _update_training_visualizations(output_dir: Path, semantic: bool) -> Path:
    from event_llm.visualize import _read_rows, render_semantic_accuracy, render_training

    directory = output_dir / "visualizations"
    directory.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(output_dir / "train_metrics.jsonl")
    render_training(rows, directory / "training.png")
    if semantic:
        render_semantic_accuracy(rows, directory / "accuracy.png")
    return directory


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
    diffusion_eps: float = 1e-3,
    diffusion_training_block_size: int | None = None,
    joint_diffusion_weight: float = 0.3,
    components: dict[str, torch.Tensor] | None = None,
    global_diffusion: bool = False,
    diffusion_group_tokens: int | None = None,
    diffusion_group_examples: int | None = None,
) -> torch.Tensor:
    get_many = getattr(feature_cache, "get_many", None)
    items = get_many(examples) if get_many is not None else [feature_cache.get(example) for example in examples]
    features = stack_feature_tensors([item[0] for item in items])
    masks = stack_feature_tensors([item[1] for item in items])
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
                move_feature_tensor(features, language_model.device, floating=True),
                move_feature_tensor(masks, language_model.device),
            )
            event_encoding = (embeddings, event_mask)
            class_loss = F.cross_entropy(logits[labeled], targets[labeled], reduction="sum")
    if mode == "joint" and event_encoding is None:
        event_encoding = adapter(
            move_feature_tensor(features, language_model.device, floating=True),
            move_feature_tensor(masks, language_model.device),
        )
    encoding_args = {"event_encoding": event_encoding} if event_encoding is not None else {}
    def diffusion_objective() -> torch.Tensor:
        block_args = (
            {"block_size": diffusion_training_block_size}
            if diffusion_training_block_size is not None else {}
        )
        if not global_diffusion:
            return language_model.batch_diffusion_loss(
                adapter, features, masks, questions, answers,
                eps=diffusion_eps, **encoding_args, **block_args,
            )
        sums, counts = language_model.batch_diffusion_loss_stats(
            adapter, features, masks, questions, answers,
            eps=diffusion_eps, **encoding_args, **block_args,
        )
        numerator, denominator = sums.sum(), counts.sum()
        if components is not None:
            components["diffusion_sum"] = numerator.detach()
            components["diffusion_count"] = denominator.detach()
        loss = numerator / denominator
        if diffusion_group_tokens is not None:
            if diffusion_group_examples is None:
                raise ValueError("Diffusion group example count is required with its token count")
            loss = loss * (denominator * diffusion_group_examples / (diffusion_group_tokens * len(examples)))
        return loss

    base_loss = None
    if mode == "joint":
        ar_loss = language_model.batch_loss(adapter, features, masks, questions, answers, **encoding_args)
        loss = ar_loss
        base_loss = ar_loss
        if components is not None:
            components["ar"] = ar_loss.detach()
        if joint_diffusion_weight:
            diffusion_loss = diffusion_objective()
            loss = loss + joint_diffusion_weight * diffusion_loss
            if components is not None:
                components["diffusion"] = diffusion_loss.detach()
    elif mode == "diffusion":
        loss = diffusion_objective()
        base_loss = loss * 0
    elif len(examples) == 1:
        loss = language_model.loss(
            adapter, *items[0], questions[0], answers[0], **encoding_args
        )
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
        if base_loss is not None:
            base_loss = base_loss + event_class_loss_weight * class_loss / len(examples)
    if global_diffusion and components is not None and base_loss is not None:
        components["base"] = base_loss.detach()
    return loss


def _initialize_adapter(
    adapter: torch.nn.Module, config: dict[str, Any], checkpoint: Path, test_hash: str
) -> None:
    source = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    keys = (
        "lm_hidden_size", "max_windows",
        "adapter_hidden_size", "attention_heads", "transformer_layers",
        "backend", "f3_model", "window_ms", "lm_model", "mode",
        "resampler_cls_token",
    )
    for key in keys:
        source_value = source.get(key, False) if key == "resampler_cls_token" else source.get(key)
        target_value = config.get(key, False) if key == "resampler_cls_token" else config.get(key)
        if source_value != target_value:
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


def _global_answer_token_count(
    examples: list[Example], language_model: NemotronLanguageModel,
    device: torch.device, world_size: int,
) -> int:
    count = torch.tensor(
        sum(language_model._answer_ids(example.answer).numel() for example in examples),
        device=device, dtype=torch.long,
    )
    if world_size > 1:
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    if count.item() <= 0:
        raise ValueError("Diffusion optimizer group has no answer tokens")
    return int(count.item())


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
    learning_rate: float | None = None,
    diffusion_totals: tuple[list[float], float, float, float] | None = None,
) -> None:
    if diffusion_totals is None:
        totals = torch.tensor([sum(losses), len(losses)], device=device, dtype=torch.float64)
    else:
        base, numerator, denominator, _ = diffusion_totals
        totals = torch.tensor(
            [sum(base), len(base), numerator, denominator], device=device, dtype=torch.float64
        )
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    if rank != 0:
        return
    elapsed = time.perf_counter() - started
    mean_loss = (totals[0] / totals[1]).item()
    if diffusion_totals is not None and totals[3].item():
        mean_loss += diffusion_totals[3] * (totals[2] / totals[3]).item()
    record = {
        "epoch": epoch,
        "phase": phase,
        "completed_examples": completed,
        "total_examples": total,
        "mean_loss": mean_loss,
        "elapsed_seconds": elapsed,
        "estimated_remaining_seconds": elapsed * (total - completed) / completed,
        "rank0_gpu_allocated_gib": (
            torch.cuda.memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "rank0_gpu_reserved_gib": (
            torch.cuda.memory_reserved(device) / 1024**3 if device.type == "cuda" else None
        ),
    }
    if learning_rate is not None:
        record["learning_rate"] = learning_rate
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


def _cosine_lr_factor(update: int, total_updates: int, warmup_updates: int, minimum: float) -> float:
    if not 0 <= update < total_updates or not 0 <= warmup_updates < total_updates:
        raise ValueError("Invalid optimizer update or warmup duration")
    if update < warmup_updates:
        return (update + 1) / warmup_updates
    progress = (update - warmup_updates + 1) / (total_updates - warmup_updates)
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def _precompute_clip_cache(
    groups: list[tuple[CLIPFeatureCache, list[Example]]], batch_size: int,
    workers: int, rank: int, world_size: int,
) -> None:
    seen: set[Path] = set()
    for cache, examples in groups:
        unique = []
        for example in examples:
            path = resolve_event_path(cache.data_root, example.event_data)
            cache_path = cache._cache_path(example, path)
            if cache_path not in seen:
                seen.add(cache_path)
                unique.append(example)
        local = unique[rank::world_size]
        if rank == 0:
            print(f"Precomputing CLIP features: {len(unique)} unique event files.", flush=True)
        with cache.prefetch(local, workers):
            for start in range(0, len(local), batch_size):
                cache.get_many(local[start:start + batch_size])
                completed = min(start + batch_size, len(local))
                if rank == 0 and (start == 0 or completed == len(local) or
                                  (start // batch_size + 1) % 25 == 0):
                    print(f"CLIP cache rank 0: {completed}/{len(local)} files", flush=True)
        if world_size > 1:
            dist.barrier()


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


def run_semantic_adaptation(args: Any) -> None:
    if not args.distributed:
        device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        _run_semantic_adaptation(args, device, rank=0, world_size=1)
        return
    if args.device is not None:
        raise ValueError("Do not pass --device with --distributed; torchrun assigns GPUs")
    if not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
        raise ValueError("--distributed requires CUDA and a torchrun launch")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    try:
        _run_semantic_adaptation(
            args, torch.device("cuda", local_rank), dist.get_rank(), dist.get_world_size(),
        )
    finally:
        dist.destroy_process_group()


def _unique_labeled_examples(
    examples: list[Example], data_root: Path, class_indices: dict[str, int],
) -> list[tuple[Example, int]]:
    selected: dict[Path, tuple[Example, int]] = {}
    for example in examples:
        label = class_indices.get(event_class_id(example.event_data))
        if label is None:
            continue
        path = resolve_event_path(data_root, example.event_data)
        selected.setdefault(path, (example, label))
    return list(selected.values())


def _semantic_batch(
    batch: list[tuple[Example, int]], cache: FeatureCache,
    adapter: ResamplerEventAdapter, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    items = cache.get_many([example for example, _ in batch])
    features = torch.stack([item[0] for item in items]).to(device=device, dtype=torch.float32)
    masks = torch.stack([item[1] for item in items]).to(device=device)
    targets = torch.tensor([label for _, label in batch], device=device, dtype=torch.long)
    logits = adapter.classify(features, masks)
    return F.cross_entropy(logits, targets), logits, targets


def _semantic_totals(
    values: tuple[float, int, int, int], device: torch.device, world_size: int,
) -> tuple[float, int, int, int]:
    totals = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    loss_sum, count, top1, top5 = totals.tolist()
    return loss_sum, int(count), int(top1), int(top5)


def _run_semantic_adaptation(args: Any, device: torch.device, rank: int, world_size: int) -> None:
    if args.epochs <= 0 or args.train_limit <= 0 or args.validation_limit <= 0:
        raise ValueError("epochs and train/validation limits must be positive")
    if args.freeze_f3_epochs < 0 or args.freeze_f3_epochs >= args.epochs:
        raise ValueError("freeze-f3-epochs must be non-negative and smaller than epochs")
    if (args.micro_batch_size <= 0 or args.gradient_accumulation_steps <= 0
            or args.log_every <= 0 or args.max_windows <= 0 or args.f3_window_batch_size <= 0):
        raise ValueError("batch, accumulation, logging, window, and F3 window sizes must be positive")
    if world_size > 1 and args.gradient_accumulation_steps < 2 * world_size:
        raise ValueError("Distributed training requires at least one example per rank per update")
    if args.data_workers < 0:
        raise ValueError("data-workers must be non-negative")
    if args.visualization_examples <= 0:
        raise ValueError("visualization-examples must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate must be finite and positive")
    if not math.isfinite(args.f3_learning_rate) or args.f3_learning_rate <= 0:
        raise ValueError("f3-learning-rate must be finite and positive")
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        raise ValueError("max-grad-norm must be finite and positive")
    if args.resampler_queries <= 0 or args.attention_heads <= 0:
        raise ValueError("resampler-queries and attention-heads must be positive")
    if args.adapter_hidden_size % args.attention_heads:
        raise ValueError("adapter-hidden-size must be divisible by attention-heads")

    output_dir = Path(args.output_dir)
    if any((output_dir / name).exists() for name in ("config.json", "adapter.pt", "f3.pt")):
        raise FileExistsError(f"Refusing to overwrite an existing checkpoint in {output_dir}")
    if args.save_every_epoch and (output_dir / "checkpoints").exists():
        raise FileExistsError(f"Refusing to overwrite checkpoints in {output_dir}")
    synsets = load_imagenet_synsets(Path(args.imagenet_synsets))
    class_names = load_imagenet_synset_names(Path(args.imagenet_synset_names), synsets)
    class_indices = {synset: index for index, synset in enumerate(synsets)}
    data_root, test_file = Path(args.data_root), Path(args.test_jsonl)
    if not Path(args.annotations).is_file():
        raise FileNotFoundError(f"EventGPT annotation JSON was not found: {args.annotations}")
    if not test_file.is_file():
        raise FileNotFoundError(f"Reviewed test JSONL was not found: {test_file}")
    examples = load_eventgpt_examples(Path(args.annotations))
    test_examples = read_reviewed_examples(test_file, expected_count=args.test_count)
    split = None
    if rank == 0:
        split = select_train_validation_examples(
            examples, test_examples, data_root, args.train_limit, args.validation_limit,
            args.validation_fraction, args.seed,
            validation_data_root=(
                Path(args.validation_data_root) if args.validation_data_root else None
            ),
        )
    if world_size > 1:
        shared_split = [split]
        dist.broadcast_object_list(shared_split, src=0, device=device)
        split = shared_split[0]
    if split is None:
        raise RuntimeError("Classification split was not distributed")
    train_rows, validation_rows, missing_count = split
    validation_root = Path(args.validation_data_root) if args.validation_data_root else data_root
    train_examples = _unique_labeled_examples(train_rows, data_root, class_indices)
    validation_examples = _unique_labeled_examples(validation_rows, validation_root, class_indices)
    if len(train_examples) < 2 or not validation_examples:
        raise ValueError(
            "ImageNet classification requires at least two unique labeled training streams "
            "and one unique labeled validation stream"
        )
    if len({label for _, label in train_examples}) < 2:
        raise ValueError("ImageNet classification requires at least two training classes")

    _set_seed(args.seed)
    extractor_config = {
        "backend": "f3", "f3_model": DEFAULT_F3_MODEL,
        "f3_compile": args.f3_compile, "gradient_checkpointing": False,
        "window_ms": args.window_ms, "max_windows": args.max_windows,
        "pool_size": 24, "f3_preserve_aspect_ratio": False,
        "f3_polarity_features": False, "f3_crop_sensor": True,
        "f3_pool_mode": "none", "f3_raw_features": True,
        "f3_input_size": [640, 480], "f3_reverse_time": True,
        "f3_center_sensor": False, "f3_sensor_size": list(DEFAULT_F3_SENSOR_SIZE),
    }
    extractor = build_extractor(extractor_config, device)
    extractor.keep_features_on_device = True
    feature_cache = FeatureCache(extractor, data_root, Path(args.cache_dir), enabled=False)
    feature_cache.window_batch_size = 1
    validation_cache = feature_cache
    if args.validation_data_root:
        validation_cache = FeatureCache(extractor, validation_root, Path(args.cache_dir), enabled=False)
        validation_cache.window_batch_size = 1
    with torch.no_grad():
        first_features, _ = feature_cache.get(train_examples[0][0])
    feature_dim = int(first_features.shape[-1])
    del first_features
    adapter_config = {
        "feature_dim": feature_dim, "lm_hidden_size": args.lm_hidden_size,
        "max_windows": args.max_windows, "pool_size": 24,
        "adapter_hidden_size": args.adapter_hidden_size,
        "attention_heads": args.attention_heads,
        "transformer_layers": args.transformer_layers,
        "adapter_variant": "resampler", "resampler_queries": args.resampler_queries,
        "resampler_architecture": "spatial_downsample",
        "resampler_classifier_input": "latent", "resampler_cls_token": True,
        "resampler_cls_to_lm": True,
        "event_class_names": synsets,
    }
    adapter = build_adapter({**extractor_config, **adapter_config}).to(device)
    if world_size > 1:
        for parameter in adapter.parameters():
            dist.broadcast(parameter.data, src=0)
    projection_parameters = {id(parameter) for parameter in adapter.output_projection.parameters()}
    trainable_parameters = [
        parameter for parameter in adapter.parameters() if id(parameter) not in projection_parameters
    ]
    optimizer = torch.optim.AdamW([
        {"params": trainable_parameters, "lr": args.learning_rate},
    ])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config = {
        **extractor_config, **adapter_config, "lm_model": DEFAULT_LM_MODEL,
        "training_stage": "semantic-adaptation", "mode": "autoregressive",
        "seed": args.seed, "epochs": args.epochs,
        "train_limit": args.train_limit, "validation_limit": args.validation_limit,
        "validation_fraction": args.validation_fraction,
        "validation_data_root": args.validation_data_root,
        "micro_batch_size": args.micro_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate, "f3_learning_rate": args.f3_learning_rate,
        "freeze_f3_epochs": args.freeze_f3_epochs, "max_grad_norm": args.max_grad_norm,
        "f3_compile": args.f3_compile, "f3_window_batch_size": args.f3_window_batch_size,
        "data_workers": args.data_workers, "finetune_f3": True,
        "f3_finetuned": True, "f3_adapted": False, "f3_checkpoint": None,
        "grounding_loss_weight": 0.0, "event_class_loss_weight": 1.0,
        "class_vocabulary_source": str(Path(args.imagenet_synsets)),
        "class_name_mapping_source": str(Path(args.imagenet_synset_names)),
        "class_vocabulary_sha256": hashlib.sha256(
            Path(args.imagenet_synsets).read_bytes()
        ).hexdigest(),
        "class_name_mapping_sha256": hashlib.sha256(
            Path(args.imagenet_synset_names).read_bytes()
        ).hexdigest(),
        "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "split_train_ids_sha256": hashlib.sha256(
            json.dumps([example.id for example in train_rows]).encode()
        ).hexdigest(),
        "split_validation_ids_sha256": hashlib.sha256(
            json.dumps([example.id for example in validation_rows]).encode()
        ).hexdigest(),
        "train_ids_sha256": hashlib.sha256(
            json.dumps([example.id for example, _ in train_examples]).encode()
        ).hexdigest(),
        "validation_ids_sha256": hashlib.sha256(
            json.dumps([example.id for example, _ in validation_examples]).encode()
        ).hexdigest(),
        "world_size": world_size,
    }
    if rank == 0:
        for phase, rows, data_root_for_rows in (
            ("train", train_examples, data_root),
            ("validation", validation_examples, validation_root),
        ):
            manifest = output_dir / f"classification_{phase}.jsonl"
            with manifest.open("w", encoding="utf-8") as handle:
                for example, label in rows:
                    synset = synsets[label]
                    handle.write(json.dumps({
                        "event_data": example.event_data, "synset": synset, "label": label,
                        "class_name": class_names[synset],
                    }, ensure_ascii=False) + "\n")
        (output_dir / "event_class_names.json").write_text(
            json.dumps(class_names, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        print(
            f"Semantic adaptation: {len(train_examples)} unique labeled training streams, "
            f"{len(validation_examples)} unique labeled validation streams, "
            f"{len({label for _, label in train_examples})} training classes, "
            f"{missing_count} missing annotation rows.",
            flush=True,
        )

    metrics_path, progress_path = output_dir / "train_metrics.jsonl", output_dir / "progress.jsonl"
    best_accuracy, best_loss = -1.0, float("inf")
    metrics_context = metrics_path.open("w", encoding="utf-8") if rank == 0 else nullcontext(None)
    progress_context = progress_path.open("w", encoding="utf-8") if rank == 0 else nullcontext(None)
    with metrics_context as metrics_handle, progress_context as progress_handle, ExitStack() as prefetch_context:
        for epoch in range(1, args.epochs + 1):
            if world_size > 1:
                dist.barrier()
            if epoch == args.freeze_f3_epochs + 1:
                extractor.enable_training()
                f3_parameters = [parameter for parameter in extractor.model.parameters()
                                 if parameter.requires_grad]
                if world_size > 1:
                    for parameter in f3_parameters:
                        dist.broadcast(parameter.data, src=0)
                optimizer.add_param_group({"params": f3_parameters, "lr": args.f3_learning_rate})
                trainable_parameters.extend(f3_parameters)
                feature_cache.window_batch_size = args.f3_window_batch_size
                validation_cache.window_batch_size = args.f3_window_batch_size
                if rank == 0:
                    print(f"Epoch {epoch}: F3 unfrozen; semantic adaptation continues.", flush=True)

            epoch_started = time.perf_counter()
            adapter.train()
            shuffled = list(train_examples)
            random.Random(args.seed + epoch).shuffle(shuffled)
            train_losses: list[float] = []
            train_correct = train_top5 = 0
            prefetch = getattr(feature_cache, "prefetch", None)
            if prefetch is not None:
                local_examples = (
                    example
                    for start in range(0, len(shuffled), args.gradient_accumulation_steps)
                    for example, _ in shuffled[start:start + args.gradient_accumulation_steps][rank::world_size]
                )
                prefetch_context.enter_context(prefetch(local_examples, args.data_workers))
            for group_start in range(0, len(shuffled), args.gradient_accumulation_steps):
                group = shuffled[group_start:group_start + args.gradient_accumulation_steps]
                optimizer.zero_grad(set_to_none=True)
                local_group = group[rank::world_size]
                for start in range(0, len(local_group), args.micro_batch_size):
                    batch = local_group[start:start + args.micro_batch_size]
                    loss, logits, targets = _semantic_batch(batch, feature_cache, adapter, device)
                    (loss * (len(batch) / len(group))).backward()
                    train_losses.extend([float(loss.detach().item())] * len(batch))
                    top = logits.topk(5, dim=1).indices
                    train_correct += int((logits.argmax(dim=1) == targets).sum().item())
                    train_top5 += int((top == targets[:, None]).any(dim=1).sum().item())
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
                        gradient.copy_(flattened[offset:offset + size].view_as(gradient))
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
            train_loss_sum, train_count, train_correct, train_top5 = _semantic_totals(
                (sum(train_losses), len(train_losses), train_correct, train_top5), device, world_size,
            )

            adapter.eval()
            validation_losses: list[float] = []
            validation_correct = validation_top5 = 0
            visualization_rows: list[dict[str, str]] = []
            validation_started = time.perf_counter()
            group_size = args.micro_batch_size * world_size
            validation_prefetch = getattr(validation_cache, "prefetch", None)
            if validation_prefetch is not None:
                prefetch_context.enter_context(validation_prefetch(
                    (example for example, _ in validation_examples[rank::world_size]),
                    args.data_workers,
                ))
            with torch.no_grad():
                for start in range(0, len(validation_examples), group_size):
                    group = validation_examples[start:start + group_size]
                    batch = group[rank::world_size]
                    if batch:
                        loss, logits, targets = _semantic_batch(batch, validation_cache, adapter, device)
                        validation_losses.extend([float(loss.item())] * len(batch))
                        validation_correct += int((logits.argmax(dim=1) == targets).sum().item())
                        validation_top5 += int(
                            (logits.topk(5, dim=1).indices == targets[:, None]).any(dim=1).sum().item()
                        )
                        if rank == 0 and args.visualize_every_epoch:
                            for (example, label), predicted in zip(batch, logits.argmax(dim=1).tolist()):
                                if len(visualization_rows) >= args.visualization_examples:
                                    break
                                truth, prediction = synsets[label], synsets[predicted]
                                visualization_rows.append({
                                    "event_data": example.event_data,
                                    "reference": f"{class_names[truth]} ({truth})",
                                    "prediction": f"{class_names[prediction]} ({prediction})",
                                })
                    completed = start + len(group)
                    step = start // group_size + 1
                    if step == 1 or step % args.log_every == 0 or completed == len(validation_examples):
                        _log_progress(
                            progress_handle, rank, world_size, device, epoch, "validation",
                            completed, len(validation_examples), validation_losses, validation_started,
                        )
            prefetch_context.close()
            val_loss_sum, val_count, val_correct, val_top5 = _semantic_totals(
                (sum(validation_losses), len(validation_losses), validation_correct, validation_top5),
                device, world_size,
            )
            record = {
                "epoch": epoch, "training_phase": (
                    "semantic-joint" if epoch > args.freeze_f3_epochs else "semantic-frozen-f3"
                ),
                "train_loss": train_loss_sum / train_count,
                "train_top1_accuracy": train_correct / train_count,
                "train_top5_accuracy": train_top5 / train_count,
                "validation_loss": val_loss_sum / val_count,
                "validation_top1_accuracy": val_correct / val_count,
                "validation_top5_accuracy": val_top5 / val_count,
                "train_examples": train_count, "validation_examples": val_count,
                "elapsed_seconds": time.perf_counter() - epoch_started,
            }
            if rank == 0:
                assert metrics_handle is not None
                metrics_handle.write(json.dumps(record) + "\n")
                metrics_handle.flush()
                print(
                    f"epoch={epoch} semantic_train_top1={record['train_top1_accuracy']:.4f} "
                    f"validation_top1={record['validation_top1_accuracy']:.4f} "
                    f"validation_top5={record['validation_top5_accuracy']:.4f} "
                    f"validation_loss={record['validation_loss']:.4f}",
                    flush=True,
                )
            is_best = (
                record["validation_top1_accuracy"] > best_accuracy
                or (record["validation_top1_accuracy"] == best_accuracy
                    and record["validation_loss"] < best_loss)
            )
            if rank == 0:
                checkpoint_config = {
                    **model_config, "training_phase": record["training_phase"],
                    "validation_top1_accuracy": record["validation_top1_accuracy"],
                    "validation_top5_accuracy": record["validation_top5_accuracy"],
                    "best_checkpoint_metric": "validation_top1_accuracy",
                }
                if is_best:
                    best_accuracy = record["validation_top1_accuracy"]
                    best_loss = record["validation_loss"]
                    _save_checkpoint(
                        output_dir, adapter, checkpoint_config, epoch, best_loss, extractor.model,
                    )
                if args.save_every_epoch:
                    _save_checkpoint(
                        output_dir / "checkpoints" / f"epoch_{epoch:03d}", adapter,
                        checkpoint_config, epoch, record["validation_loss"], extractor.model,
                    )
                if args.visualize_every_epoch:
                    from event_llm.visualize import render_examples

                    directory = _update_training_visualizations(output_dir, semantic=True)
                    render_examples(visualization_rows, validation_root, directory, epoch)
            if world_size > 1:
                dist.barrier()
    if rank == 0:
        print(f"Saved best semantic checkpoint to {output_dir}", flush=True)


def _run_training(args: Any, device: torch.device, rank: int, world_size: int) -> None:
    fused = args.backend in ("f3-clip", "event-clip")
    uses_f3 = args.backend in ("f3", "f3-clip")
    uses_voxels = args.backend == "event-clip"
    clip_backends = ("f3-clip", "clip", "event-clip")
    resampler_backends = ("f3", "f3-clip", "clip", "event-clip")
    if args.micro_batch_size is None:
        args.micro_batch_size = 1
    if args.grounding_loss_weight is None:
        args.grounding_loss_weight = 0.0
    if args.event_class_loss_weight is None:
        args.event_class_loss_weight = 0.0
    if args.adapter_variant is None:
        args.adapter_variant = "resampler" if args.backend in resampler_backends else "standard"
    if uses_f3 and args.pool_size is not None and not getattr(args, "_f3_pool_size_defaulted", False):
        raise ValueError("--pool-size does not apply to unpooled F3 features")
    if args.pool_size is None:
        args.pool_size = 24 if uses_f3 else 8
        args._f3_pool_size_defaulted = uses_f3
    if args.f3_pool_mode is None:
        args.f3_pool_mode = "none" if uses_f3 else "avg"
    if uses_f3:
        if args.adapter_variant != "resampler":
            raise ValueError("F3 training requires the resampler adapter")
        if args.f3_polarity_features:
            raise ValueError("Unpooled F3 features do not support polarity-count maps")
        if args.f3_pool_mode != "none":
            raise ValueError("--f3-pool-mode does not apply to unpooled F3 features")
        args.f3_crop_sensor = True
    if fused and (args.finetune_f3 or args.freeze_f3_epochs):
        raise ValueError("Fused CLIP backends require a frozen F3 backbone")
    if args.precompute_clip_cache and (not fused or args.no_feature_cache):
        raise ValueError("--precompute-clip-cache requires f3-clip or event-clip and feature caching")
    if args.event_time_bins <= 0:
        raise ValueError("event-time-bins must be positive")
    if not uses_voxels and args.event_time_bins != 20:
        raise ValueError("--event-time-bins requires the event-clip backend")
    if args.backend in clip_backends and args.grounding_loss_weight:
        raise ValueError("CLIP comparison does not use grounding loss")
    if args.backend in clip_backends and args.event_class_loss_weight:
        if args.resampler_cls_token is False or args.resampler_cls_to_lm is True:
            raise ValueError("CLIP classification requires a dedicated CLS query excluded from language tokens")
        args.resampler_cls_token = True
    if args.backend in clip_backends and (
        (args.resampler_cls_token is True and not args.event_class_loss_weight)
        or args.resampler_cls_to_lm is True
    ):
        raise ValueError("CLIP comparison uses language queries only")
    if args.backend in resampler_backends and args.resampler_queries != 128:
        raise ValueError("F3/CLIP training requires 128 language queries")
    if fused and args.init_checkpoint:
        raise ValueError("Fused CLIP backends require a fresh adapter; use --f3-checkpoint for adapted F3")
    if (args.epochs <= 0 or args.gradient_accumulation_steps <= 0
            or args.micro_batch_size <= 0 or args.log_every <= 0 or args.pool_size <= 0):
        raise ValueError("epochs, gradient accumulation, micro-batch size, log interval, and pool size must be positive")
    if args.mode in ("diffusion", "joint") and args.backend not in ("f3", "f3-clip"):
        raise ValueError("The diffusion comparison uses the F3 or F3-CLIP encoder")
    if args.mode == "diffusion" and args.micro_batch_size <= 0:
        raise ValueError("Diffusion mode requires a positive micro-batch size")
    if not math.isfinite(args.diffusion_eps) or not 0 < args.diffusion_eps < 1:
        raise ValueError("diffusion eps must be finite and in (0, 1)")
    if args.diffusion_training_block_size is not None:
        if args.mode not in ("diffusion", "joint") or args.diffusion_training_block_size <= 0:
            raise ValueError("Diffusion training block size requires diffusion or joint mode and must be positive")
    if not math.isfinite(args.joint_diffusion_weight) or args.joint_diffusion_weight <= 0:
        raise ValueError("joint diffusion weight must be finite and positive")
    if args.joint_ar_warmup_epochs < 0 or args.joint_ar_warmup_epochs >= args.epochs:
        raise ValueError("joint AR warmup epochs must be non-negative and smaller than epochs")
    if args.joint_ar_warmup_epochs and args.mode != "joint":
        raise ValueError("joint AR warmup requires joint mode")
    if args.mode == "joint" and args.diffusion_training_block_size is None:
        args.diffusion_training_block_size = 32
    if not math.isfinite(args.grounding_loss_weight) or args.grounding_loss_weight < 0:
        raise ValueError("grounding loss weight must be finite and non-negative")
    if not math.isfinite(args.grounding_margin) or args.grounding_margin < 0:
        raise ValueError("grounding margin must be finite and non-negative")
    if not math.isfinite(args.event_class_loss_weight) or args.event_class_loss_weight < 0:
        raise ValueError("event class loss weight must be finite and non-negative")
    if not math.isfinite(args.learning_rate) or args.learning_rate < 0:
        raise ValueError("learning rate must be finite and non-negative")
    if not math.isfinite(args.warmup_ratio) or not 0 <= args.warmup_ratio < 1:
        raise ValueError("warmup ratio must be finite and in [0, 1)")
    if not math.isfinite(args.min_lr_ratio) or not 0 <= args.min_lr_ratio <= 1:
        raise ValueError("minimum learning rate ratio must be finite and in [0, 1]")
    if args.grounding_loss_weight and (args.mode != "autoregressive" or args.micro_batch_size < 2):
        raise ValueError(
            "Grounding loss requires autoregressive mode and micro-batch-size at least 2; "
            "use --grounding-loss-weight 0 to disable it"
        )
    if args.grounding_loss_weight and args.gradient_accumulation_steps < 2 * world_size:
        raise ValueError("Grounding loss requires at least two examples per rank in each full accumulation group")
    if args.adapter_variant != "standard" and args.backend not in resampler_backends:
        raise ValueError("The selected adapter variant requires the F3 backend")
    if args.backend in ("clip", "event-clip") and args.adapter_variant != "resampler":
        raise ValueError("CLIP training requires the resampler adapter")
    if args.resampler_queries <= 0:
        raise ValueError("resampler-queries must be positive")
    if not uses_f3 and (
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
    if args.event_class_loss_weight and args.adapter_variant not in ("grounded", "resampler"):
        raise ValueError("Event class loss requires a grounded or resampler adapter")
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
    if args.visualization_examples <= 0 or args.visualization_max_new_tokens <= 0:
        raise ValueError("Visualization example and token counts must be positive")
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
        expected = source_config.get("split_validation_ids_sha256")
        if expected is not None:
            current = hashlib.sha256(
                json.dumps([example.id for example in validation_examples]).encode()
            ).hexdigest()
            if current != expected:
                raise ValueError(
                    "Initial checkpoint split_validation_ids_sha256 does not match the requested split"
                )
    if args.max_windows is None:
        args.max_windows = (
            source_config["max_windows"] if args.init_checkpoint
            else 3 if args.backend in resampler_backends else 5
        )
    if args.resampler_cls_token is None:
        args.resampler_cls_token = (
            source_config.get("resampler_cls_token", False) if args.init_checkpoint else False
        )
    if args.resampler_cls_to_lm is None:
        args.resampler_cls_to_lm = (
            source_config.get("resampler_cls_to_lm", False)
            if args.init_checkpoint else False
        )
    if args.resampler_cls_to_lm and not args.resampler_cls_token:
        raise ValueError("--resampler-cls-to-lm requires --resampler-cls-token")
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
    if (uses_f3 or uses_voxels) and resampler_architecture != "spatial_downsample":
        raise ValueError("F3 training requires the spatial_downsample architecture and a fresh compatible checkpoint")
    reverse_time = args.f3_reverse_time
    if reverse_time is None:
        reverse_time = (
            source_config.get("f3_reverse_time", False)
            if args.init_checkpoint and uses_f3 else uses_f3
        )
    preserve_aspect_ratio = args.f3_preserve_aspect_ratio
    if preserve_aspect_ratio is None:
        if args.f3_center_sensor or args.f3_checkpoint:
            preserve_aspect_ratio = False
        elif args.init_checkpoint and uses_f3:
            preserve_aspect_ratio = source_config.get("f3_preserve_aspect_ratio", False)
        else:
            preserve_aspect_ratio = uses_f3 and args.f3_model != DEFAULT_F3_MODEL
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
        "f3_raw_features": uses_f3,
        "f3_input_size": [640, 480] if uses_f3 else None,
        "f3_reverse_time": reverse_time,
        "f3_center_sensor": args.f3_center_sensor,
        "f3_sensor_size": (
            source_config.get("f3_sensor_size") if args.init_checkpoint
            else list(DEFAULT_F3_SENSOR_SIZE) if uses_f3 else None
        ),
        "event_time_bins": args.event_time_bins if uses_voxels else None,
        "event_voxel_polarity": False if uses_voxels else None,
        "event_voxel_bin_convention": EventVoxelExtractor.bin_convention if uses_voxels else None,
        "event_voxel_size": list(EventVoxelExtractor.grid_size) if uses_voxels else None,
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
    if isinstance(extractor, F3FeatureExtractor) or (
        isinstance(extractor, F3CLIPFeatureExtractor) and isinstance(extractor.f3, F3FeatureExtractor)
    ):
        (extractor.f3 if fused else extractor).keep_features_on_device = True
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
    cache_enabled = not args.no_feature_cache and not f3_finetuned and not uses_f3
    if uses_f3 and not args.finetune_f3 and rank == 0:
        print("Raw F3 feature caching is disabled to avoid large disk usage.", flush=True)
    def make_cache(root: Path):
        if isinstance(extractor, F3CLIPFeatureExtractor):
            return F3CLIPFeatureCache(extractor, root, Path(args.cache_dir), enabled=not args.no_feature_cache)
        return FeatureCache(extractor, root, Path(args.cache_dir), enabled=cache_enabled)

    feature_cache = make_cache(data_root)
    feature_cache.window_batch_size = args.f3_window_batch_size if not args.freeze_f3_epochs else 1
    validation_cache = feature_cache
    if args.validation_data_root:
        validation_cache = make_cache(Path(args.validation_data_root))
        validation_cache.window_batch_size = feature_cache.window_batch_size
    if args.precompute_clip_cache:
        if not isinstance(feature_cache, F3CLIPFeatureCache) or not isinstance(
            validation_cache, F3CLIPFeatureCache
        ):
            raise TypeError("CLIP precomputation requires F3-CLIP feature caches")
        if not isinstance(feature_cache.clip_cache, CLIPFeatureCache) or not isinstance(
            validation_cache.clip_cache, CLIPFeatureCache
        ):
            raise TypeError("CLIP precomputation requires CLIP feature extractors")
        _precompute_clip_cache(
            [(feature_cache.clip_cache, train_examples), (validation_cache.clip_cache, validation_examples)],
            args.micro_batch_size, args.data_workers, rank, world_size,
        )
    language_model = NemotronLanguageModel(args.lm_model, device=device)

    with torch.no_grad():
        first_features, _ = feature_cache.get(train_examples[0])
    feature_dim = int((first_features[0] if fused else first_features).shape[-1])
    clip_feature_dim = int(first_features[1].shape[-1]) if fused else 0
    clip_num_patches = (
        int(first_features[1].shape[-2]) if fused
        else int(first_features.shape[-2]) if args.backend == "clip" else 0
    )
    del first_features
    if args.event_class_loss_weight:
        event_class_names = (
            source_config["event_class_names"] if source_config.get("event_class_names")
            else sorted({event_class_id(example.event_data) for example in train_examples} - {""})
        )
    elif args.init_checkpoint:
        event_class_names = source_config.get("event_class_names", [])
    else:
        event_class_names = []
    if args.event_class_loss_weight and len(event_class_names) < 2:
        raise ValueError("Event class loss requires at least two labeled training classes")
    event_class_indices = {name: index for index, name in enumerate(event_class_names)}
    labeled = sum(event_class_id(example.event_data) in event_class_indices for example in train_examples)
    if args.event_class_loss_weight and rank == 0:
        print(f"Event class supervision: {labeled}/{len(train_examples)} examples, "
              f"{len(event_class_names)} classes", flush=True)
    adapter_config = {
        "feature_dim": feature_dim,
        "clip_feature_dim": clip_feature_dim,
        "clip_num_patches": clip_num_patches,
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
        "resampler_cls_token": args.resampler_cls_token,
        "resampler_cls_to_lm": args.resampler_cls_to_lm,
        "event_class_names": event_class_names,
    }
    adapter = build_adapter({**extractor_config, **adapter_config}).to(device)
    default_dir = f"runs/{args.backend}_nemotron"
    if args.mode in ("diffusion", "joint"):
        default_dir += f"_{args.mode}"
    output_dir = Path(args.output_dir or default_dir)
    if args.save_every_epoch and (output_dir / "checkpoints").exists():
        raise FileExistsError(f"Refusing to overwrite checkpoints in {output_dir}")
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
    f3_model = extractor.model if (f3_finetuned or f3_adapted) and isinstance(
        extractor, (F3FeatureExtractor, F3CLIPFeatureExtractor)
    ) else None
    f3_parameters = [p for p in f3_model.parameters() if p.requires_grad] if args.finetune_f3 else []
    trainable_parameters = list(adapter.parameters()) + f3_parameters
    trainable_parameter_count = sum(parameter.numel() for parameter in trainable_parameters)
    if isinstance(adapter, ResamplerEventAdapter):
        f3_tokens = math.prod(adapter.grid_size) if adapter.has_f3 else 0
        clip_tokens = adapter.clip_num_patches if adapter.clip_projection is not None else 0
        input_tokens_per_window = {
            "event" if uses_voxels else "f3": f3_tokens, "clip": clip_tokens, "total": f3_tokens + clip_tokens,
        }
    else:
        input_tokens_per_window = None
    if rank == 0:
        print(f"Trainable parameters: {trainable_parameter_count:,}; "
              f"input tokens per window: {input_tokens_per_window}; "
              f"maximum windows: {args.max_windows}", flush=True)
    if world_size > 1:
        for parameter in trainable_parameters:
            dist.broadcast(parameter.data, src=0)
    parameter_groups = [{"params": list(adapter.parameters()), "lr": args.learning_rate}]
    if f3_parameters:
        parameter_groups.append({"params": f3_parameters, "lr": args.f3_learning_rate})
    optimizer = torch.optim.AdamW(parameter_groups)
    total_updates = math.ceil(len(train_examples) / args.gradient_accumulation_steps) * args.epochs
    warmup_updates = (
        min(total_updates - 1, max(1, round(total_updates * args.warmup_ratio)))
        if args.warmup_ratio > 0 else 0
    )
    updates_completed = 0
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
        "diffusion_eps": args.diffusion_eps,
        "diffusion_training_block_size": args.diffusion_training_block_size,
        "joint_diffusion_weight": args.joint_diffusion_weight if args.mode == "joint" else None,
        "joint_ar_warmup_epochs": args.joint_ar_warmup_epochs if args.mode == "joint" else None,
        "diffusion_loss_normalization": (
            "global_answer_tokens" if args.mode in ("diffusion", "joint")
            and args.diffusion_loss_normalization == "global_answer_tokens"
            else "eligible_block_tokens" if args.diffusion_training_block_size is not None
            else "eligible_answer_tokens" if args.mode in ("diffusion", "joint") else None
        ),
        "data_workers": args.data_workers,
        "precompute_clip_cache": args.precompute_clip_cache,
        "learning_rate": args.learning_rate,
        "lr_schedule": args.lr_schedule,
        "warmup_ratio": args.warmup_ratio,
        "min_lr_ratio": args.min_lr_ratio,
        "total_optimizer_updates": total_updates,
        "warmup_optimizer_updates": warmup_updates if args.lr_schedule == "cosine" else 0,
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
        "trainable_parameter_count": trainable_parameter_count,
        "input_tokens_per_window": input_tokens_per_window,
        "max_input_tokens": (
            input_tokens_per_window["total"] * args.max_windows if input_tokens_per_window else None
        ),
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
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            adapter.train()
            shuffled = list(train_examples)
            random.Random(args.seed + epoch).shuffle(shuffled)
            train_losses: list[float] = []
            train_components: dict[str, list[float]] = {"ar": [], "diffusion": []}
            train_diffusion_sum = train_diffusion_count = 0.0
            train_base_losses: list[float] = []
            warmup = args.mode == "joint" and epoch <= args.joint_ar_warmup_epochs
            global_diffusion = (
                args.mode in ("diffusion", "joint")
                and args.diffusion_loss_normalization == "global_answer_tokens"
            )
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
                group_tokens = (
                    _global_answer_token_count(local_group, language_model, device, world_size)
                    if global_diffusion and not warmup else None
                )
                for batch_start in range(0, len(local_group), args.micro_batch_size):
                    batch = local_group[batch_start:batch_start + args.micro_batch_size]
                    components: dict[str, torch.Tensor] = {}
                    joint_args = ({
                        "joint_diffusion_weight": 0.0 if warmup else args.joint_diffusion_weight,
                        "components": components,
                    } if args.mode == "joint" else {})
                    if global_diffusion:
                        joint_args.update(
                            global_diffusion=True, diffusion_group_tokens=group_tokens,
                            diffusion_group_examples=len(group),
                        )
                        if args.mode == "diffusion":
                            joint_args["components"] = components
                    loss = _batch_loss(
                        batch, feature_cache, language_model, adapter, args.mode,
                        args.grounding_loss_weight, args.grounding_margin,
                        args.event_class_loss_weight, event_class_indices,
                        args.diffusion_eps, args.diffusion_training_block_size,
                        **joint_args,
                    )
                    (loss * (len(batch) / len(group))).backward()
                    train_losses.extend([float(loss.detach().item())] * len(batch))
                    for name in ("ar", "diffusion"):
                        if name in components:
                            train_components[name].extend([float(components[name].item())] * len(batch))
                    if "diffusion_sum" in components:
                        train_diffusion_sum += components["diffusion_sum"].item()
                        train_diffusion_count += components["diffusion_count"].item()
                    if "base" in components:
                        train_base_losses.extend([float(components["base"].item())] * len(batch))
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
                if args.lr_schedule == "cosine":
                    factor = _cosine_lr_factor(
                        updates_completed, total_updates, warmup_updates, args.min_lr_ratio,
                    )
                    optimizer.param_groups[0]["lr"] = args.learning_rate * factor
                    if len(optimizer.param_groups) > 1:
                        optimizer.param_groups[1]["lr"] = args.f3_learning_rate * factor
                optimizer.step()
                updates_completed += 1
                completed = group_start + len(group)
                step = group_start // args.gradient_accumulation_steps + 1
                if step == 1 or step % args.log_every == 0 or completed == len(shuffled):
                    _log_progress(
                        progress_handle, rank, world_size, device, epoch, "train",
                        completed, len(shuffled), train_losses, epoch_started,
                        learning_rate=optimizer.param_groups[0]["lr"],
                        diffusion_totals=(
                            train_base_losses, train_diffusion_sum, train_diffusion_count,
                            args.joint_diffusion_weight if args.mode == "joint" else 1.0,
                        ) if global_diffusion else None,
                    )

            prefetch_context.close()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_elapsed = time.perf_counter() - epoch_started
            train_peak_allocated = (
                torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
            )
            train_peak_reserved = (
                torch.cuda.max_memory_reserved(device) / 1024**3 if device.type == "cuda" else None
            )
            validation_loss: float | None = None
            validation_components: dict[str, list[float]] = {"ar": [], "diffusion": []}
            validation_diffusion_sum = validation_diffusion_count = 0.0
            validation_base_losses: list[float] = []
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
                            loss_args = (
                                {
                                    "diffusion_eps": args.diffusion_eps,
                                    "diffusion_training_block_size": args.diffusion_training_block_size,
                                } if args.mode in ("diffusion", "joint") else {}
                            )
                            components = {}
                            if args.mode == "joint":
                                loss_args.update(
                                    joint_diffusion_weight=args.joint_diffusion_weight,
                                    components=components,
                                )
                            if global_diffusion:
                                loss_args.update(global_diffusion=True, components=components)
                            loss = _batch_loss(
                                batch, validation_cache, language_model, adapter, args.mode,
                                **loss_args,
                            )
                            validation_losses.extend([float(loss.item())] * len(batch))
                            for name in ("ar", "diffusion"):
                                if name in components:
                                    validation_components[name].extend([float(components[name].item())] * len(batch))
                            if "diffusion_sum" in components:
                                validation_diffusion_sum += components["diffusion_sum"].item()
                                validation_diffusion_count += components["diffusion_count"].item()
                            if "base" in components:
                                validation_base_losses.extend([float(components["base"].item())] * len(batch))
                        completed = start + len(group)
                        step = start // validation_group_size + 1
                        if step == 1 or step % args.log_every == 0 or completed == len(validation_examples):
                            _log_progress(
                                progress_handle, rank, world_size, device, epoch, "validation",
                                completed, len(validation_examples), validation_losses, validation_started,
                                diffusion_totals=(
                                    validation_base_losses, validation_diffusion_sum, validation_diffusion_count,
                                    args.joint_diffusion_weight if args.mode == "joint" else 1.0,
                                ) if global_diffusion else None,
                            )
                prefetch_context.close()
                totals = torch.tensor(
                    [sum(validation_losses), len(validation_losses)], device=device, dtype=torch.float64
                )
                if world_size > 1:
                    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
                validation_loss = (totals[0] / totals[1]).item()
                if global_diffusion:
                    diffusion_totals = torch.tensor(
                        [validation_diffusion_sum, validation_diffusion_count,
                         sum(validation_components["ar"]), len(validation_components["ar"])],
                        device=device, dtype=torch.float64,
                    )
                    if world_size > 1:
                        dist.all_reduce(diffusion_totals, op=dist.ReduceOp.SUM)
                    diffusion_mean = (diffusion_totals[0] / diffusion_totals[1]).item()
                    validation_loss = (
                        (diffusion_totals[2] / diffusion_totals[3]).item()
                        + args.joint_diffusion_weight * diffusion_mean
                        if args.mode == "joint" else diffusion_mean
                    )

            totals = torch.tensor(
                [sum(train_losses), len(train_losses)], device=device, dtype=torch.float64
            )
            if world_size > 1:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            mean_train_loss = (totals[0] / totals[1]).item()
            if global_diffusion:
                global_totals = torch.tensor(
                    [sum(train_base_losses), len(train_base_losses), train_diffusion_sum, train_diffusion_count],
                    device=device, dtype=torch.float64,
                )
                if world_size > 1:
                    dist.all_reduce(global_totals, op=dist.ReduceOp.SUM)
                mean_train_loss = (global_totals[0] / global_totals[1]).item()
                if global_totals[3].item():
                    coefficient = args.joint_diffusion_weight if args.mode == "joint" else 1.0
                    mean_train_loss += coefficient * (global_totals[2] / global_totals[3]).item()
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
                "training_seconds": train_elapsed,
                "training_examples_per_second": len(train_examples) / train_elapsed,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "rank0_train_peak_allocated_gib": train_peak_allocated,
                "rank0_train_peak_reserved_gib": train_peak_reserved,
            }
            if args.mode == "joint":
                for phase, values in (("train", train_components), ("validation", validation_components)):
                    for name, losses in values.items():
                        component_totals = torch.tensor(
                            [sum(losses), len(losses)], device=device, dtype=torch.float64
                        )
                        if world_size > 1:
                            dist.all_reduce(component_totals, op=dist.ReduceOp.SUM)
                        record[f"{phase}_{name}_loss"] = (
                            (component_totals[0] / component_totals[1]).item()
                            if component_totals[1].item() else None
                        )
                if global_diffusion:
                    diffusion_totals = torch.tensor(
                        [train_diffusion_sum, train_diffusion_count,
                         validation_diffusion_sum, validation_diffusion_count],
                        device=device, dtype=torch.float64,
                    )
                    if world_size > 1:
                        dist.all_reduce(diffusion_totals, op=dist.ReduceOp.SUM)
                    for phase, offset in (("train", 0), ("validation", 2)):
                        record[f"{phase}_diffusion_loss"] = (
                            (diffusion_totals[offset] / diffusion_totals[offset + 1]).item()
                            if diffusion_totals[offset + 1].item() else None
                        )
                record["joint_ar_warmup"] = warmup
            if rank == 0:
                assert metrics_handle is not None
                metrics_handle.write(json.dumps(record) + "\n")
                metrics_handle.flush()
                print(
                    f"epoch={epoch} train_loss={mean_train_loss:.4f} "
                    f"validation_loss={validation_loss if validation_loss is not None else 'n/a'} "
                    f"seconds={elapsed:.1f} train_examples_per_second={record['training_examples_per_second']:.3f} "
                    f"rank0_train_peak_allocated_gib={train_peak_allocated}"
                )

            is_best = not warmup and (validation_loss is None or validation_loss < best_validation_loss)
            if rank == 0:
                checkpoint_config = {
                    **model_config,
                    "training_phase": record["training_phase"],
                    **({"joint_ar_warmup": warmup} if args.mode == "joint" else {}),
                    "f3_finetuned": bool(source_config.get("f3_finetuned", False))
                    or record["training_phase"] == "joint",
                }
                checkpoint_f3 = f3_model if (
                    f3_adapted or source_config.get("f3_finetuned", False)
                    or record["training_phase"] == "joint"
                ) else None
                if is_best:
                    best_validation_loss = (
                        validation_loss if validation_loss is not None else float("inf")
                    )
                    _save_checkpoint(
                        output_dir, adapter, checkpoint_config, epoch, validation_loss, checkpoint_f3,
                    )
                if args.save_every_epoch:
                    _save_checkpoint(
                        output_dir / "checkpoints" / f"epoch_{epoch:03d}",
                        adapter, checkpoint_config, epoch, validation_loss, checkpoint_f3,
                    )
                if args.visualize_every_epoch:
                    from event_llm.visualize import render_examples

                    directory = _update_training_visualizations(output_dir, semantic=False)
                    rows = []
                    with torch.inference_mode():
                        for example in validation_examples[:args.visualization_examples]:
                            features, mask = validation_cache.get(example)
                            generate = (
                                language_model.generate_diffusion if args.mode in ("diffusion", "joint")
                                else language_model.generate
                            )
                            prediction, _, _ = generate(
                                adapter, features, mask, example.question,
                                max_new_tokens=args.visualization_max_new_tokens,
                                **({
                                    "block_size": args.diffusion_training_block_size,
                                    "ar_seed": False,
                                } if args.mode in ("diffusion", "joint")
                                     and args.diffusion_training_block_size is not None else {}),
                            )
                            rows.append({
                                "event_data": example.event_data, "question": example.question,
                                "reference": example.answer, "prediction": prediction,
                            })
                    render_examples(
                        rows, Path(args.validation_data_root) if args.validation_data_root else data_root,
                        directory, epoch,
                    )
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        print(f"Saved adapter checkpoint to {output_dir / 'adapter.pt'}")

