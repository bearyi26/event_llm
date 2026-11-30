from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from event_llm.data import (
    DEFAULT_F3_SENSOR_SIZE, Example, event_class_id, f3_sensor_geometry, load_event_stream,
    load_eventgpt_examples, read_reviewed_examples, resolve_event_path,
    select_train_validation_examples,
)
from event_llm.models import F3FeatureExtractor


class UnusablePair(ValueError):
    pass


@dataclass(frozen=True)
class PredictionPair:
    context: np.ndarray
    future: np.ndarray
    rectangle: tuple[int, int, int, int]
    duration_us: float
    context_count: int


class F3PredictionBatch(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module) -> None:
        super().__init__()
        if (not encoder.variable_mode or encoder.use_upsampling
                or encoder.run_downsampled is not None):
            raise ValueError("F3 mini-batching requires the published variable, non-upsampling architecture")
        self.encoder = encoder

    def forward(self, points: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.encoder
        batch_size = counts.numel()
        if batch_size == 1:
            return model(points, counts)
        encoded = model.multi_hash_encoder(points.unsqueeze(0))[0]
        x = (points[:, 0] * model.w).round().long().clamp(0, model.w - 1)
        y = (points[:, 1] * model.h).round().long().clamp(0, model.h - 1)
        batch = torch.repeat_interleave(
            torch.arange(batch_size, device=points.device), counts, output_size=len(points),
        )
        field = encoded.new_zeros(batch_size, model.w, model.h, encoded.shape[-1])
        field.index_put_((batch, x, y), encoded, accumulate=True)
        spatial = field.permute(0, 3, 1, 2)
        for downsample, stage in zip(model.downsample_layers, model.stages):
            spatial = stage(downsample(spatial))
        features = spatial.permute(0, 2, 3, 1)
        if model.use_decoder_block:
            spatial = model.decoder(spatial)
        return model.unpatchify(model.pred(spatial)), features


def make_prediction_pair(
    events: dict[str, np.ndarray], width: int, height: int,
    max_context_events: int = 800_000,
    sensor_size: tuple[int, int] | None = DEFAULT_F3_SENSOR_SIZE,
) -> PredictionPair:
    if max_context_events <= 0:
        raise ValueError("max_context_events must be positive")
    if any(np.any(events[key] != np.floor(events[key])) for key in ("x", "y", "t")):
        raise ValueError("F3 pretraining requires integer pixel coordinates and microsecond timestamps")
    times = events["t"].astype(np.float64)
    start = times.min()
    duration = float(times.max() - start + 1)
    if duration < 40_000:
        raise UnusablePair("shorter than 40 ms")
    boundary = start + 20_000
    past = np.flatnonzero((times >= start) & (times < boundary))
    future = np.flatnonzero((times >= boundary) & (times < boundary + 20_000))
    if not past.size or not future.size:
        raise UnusablePair("empty context or future interval")
    context_count = len(past)
    if len(past) > max_context_events:
        past = past[np.linspace(0, len(past), max_context_events, endpoint=False, dtype=np.int64)]
    sensor_w, sensor_h, offset_x, offset_y = f3_sensor_geometry(events, width, height, sensor_size)
    context = np.column_stack((
        (events["x"][past] + offset_x) / width,
        (events["y"][past] + offset_y) / height,
        np.floor((boundary - times[past]) / 1000) / 20,
        events["p"][past],
    )).astype(np.float32)
    target_events = np.column_stack((
        events["x"][future] + offset_x,
        events["y"][future] + offset_y,
        np.floor((times[future] - boundary) / 1000),
    )).astype(np.int64)
    return PredictionPair(
        context, target_events, (offset_x, offset_y, sensor_w, sensor_h),
        duration, context_count,
    )


def prediction_target(
    pair: PredictionPair, width: int, height: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.zeros(1, width, height, 20, device=device)
    indices = torch.from_numpy(pair.future).to(device)
    target[0, indices[:, 0], indices[:, 1], indices[:, 2]] = 1
    valid = torch.zeros(1, width, height, dtype=torch.bool, device=device)
    x, y, w, h = pair.rectangle
    valid[:, x:x + w, y:y + h] = True
    return target, valid


def voxel_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
) -> torch.Tensor:
    if logits.shape != target.shape or valid.shape != target.shape[:3]:
        raise ValueError("F3 logits, target and valid-mask shapes do not match")
    if not valid.any():
        raise ValueError("F3 target has no valid sensor pixels")
    probability = logits.sigmoid()
    probability_correct = probability * target + (1 - probability) * (1 - target)
    mask = valid.unsqueeze(-1).expand_as(target)
    alpha = 1 - target.sum((1, 2, 3), keepdim=True) / mask.sum((1, 2, 3), keepdim=True)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    # Upstream VoxelFocalLoss averages over the entire field, including masked padding.
    return (loss * (1 - probability_correct).square()
            * (alpha * target + (1 - alpha) * (1 - target)) * mask).mean()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _label_mapping(args: argparse.Namespace, root: Path) -> dict[str, str] | None:
    if not args.class_labels:
        return None
    labels: dict[str, str] = {}
    with Path(args.class_labels).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"event_data", "class_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Class-label CSV requires event_data and class_id columns")
        for row in reader:
            path = str(resolve_event_path(root, row["event_data"]))
            label = row["class_id"].strip()
            if not label or path in labels:
                raise ValueError("Class labels must be nonempty and event paths unique")
            labels[path] = label
    return labels


def _prepare_split(
    args: argparse.Namespace, width: int, height: int, sensor_size: tuple[int, int] | None,
) -> tuple[list[Example], list[Example], dict[str, str], dict[str, object]]:
    root = Path(args.data_root)
    validation_root = Path(args.validation_data_root or args.data_root)
    examples = load_eventgpt_examples(Path(args.annotations))
    test = read_reviewed_examples(Path(args.test_jsonl), expected_count=args.test_count)
    _, validation_rows, _ = select_train_validation_examples(
        examples, test, root, 1, args.validation_limit, 0.05, args.seed,
        validation_data_root=validation_root if args.validation_data_root else None,
    )
    excluded = {str(resolve_event_path(root, e.event_data)) for e in (*test, *validation_rows)}
    excluded_ids = {e.id for e in (*test, *validation_rows)}
    train_candidates = list({
        str(resolve_event_path(root, e.event_data)): e for e in examples
        if e.id not in excluded_ids and str(resolve_event_path(root, e.event_data)) not in excluded
    }.values())
    random.Random(args.seed).shuffle(train_candidates)
    validation_candidates = list({
        str(resolve_event_path(validation_root, e.event_data)): e for e in validation_rows
    }.values())
    label_map = _label_mapping(args, root)
    labels = {
        e.event_data: (
            label_map.get(str(resolve_event_path(root, e.event_data)), "")
            if label_map is not None else event_class_id(e.event_data) if args.filename_class_labels else ""
        ) for e in (*train_candidates, *validation_candidates)
    }
    skipped: list[dict[str, str]] = []
    stats: dict[str, object] = {}

    def select(candidates: list[Example], count: int, data_root: Path, phase: str) -> list[Example]:
        selected = []
        durations = []
        contexts = []
        for example in candidates:
            if args.objective == "probe" and not labels[example.event_data]:
                continue
            try:
                pair = make_prediction_pair(
                    load_event_stream(resolve_event_path(data_root, example.event_data)),
                    width, height, args.max_context_events, sensor_size,
                )
            except UnusablePair as exc:
                skipped.append({"event_data": example.event_data, "reason": str(exc), "phase": phase})
                continue
            selected.append(example)
            durations.append(pair.duration_us)
            contexts.append(pair.context_count)
            if len(selected) == 1 or len(selected) % 250 == 0 or len(selected) == count:
                print(f"Preparing {phase} event files: {len(selected)}/{count}", flush=True)
            if len(selected) == count:
                break
        if len(selected) < count:
            raise ValueError(f"Requested {count} usable {phase} files, found only {len(selected)}")
        stats[phase] = {
            "files": len(selected), "duration_us_min": min(durations), "duration_us_max": max(durations),
            "context_events_min": min(contexts), "context_events_max": max(contexts),
            "subsampled_files": sum(n > args.max_context_events for n in contexts),
        }
        return selected

    train = select(train_candidates, args.train_files, root, "train")
    validation = select(validation_candidates, args.validation_files, validation_root, "validation")
    manifest = {
        "train_events": [e.event_data for e in train],
        "validation_events": [e.event_data for e in validation],
        "excluded_validation_events": sorted({e.event_data for e in validation_rows}),
        "excluded_test_events": sorted({e.event_data for e in test}),
        "test_sha256": hashlib.sha256(Path(args.test_jsonl).read_bytes()).hexdigest(),
        "validation_ids_sha256": _digest([e.id for e in validation_rows]),
        "skipped": skipped, "statistics": stats,
        "label_source": (
            "checked-csv" if args.class_labels else "weak-filename-synsets"
            if args.filename_class_labels else "none"
        ),
    }
    return train, validation, labels, manifest


def _descriptor(features: torch.Tensor, pair: PredictionPair, width: int, height: int) -> torch.Tensor:
    x, y, w, h = pair.rectangle
    fw, fh = features.shape[1:3]
    left, top = x * fw // width, y * fh // height
    right, bottom = math.ceil((x + w) * fw / width), math.ceil((y + h) * fh / height)
    crop = features[:, left:right, top:bottom].permute(0, 3, 1, 2).float()
    return F.normalize(F.adaptive_avg_pool2d(crop, (4, 4)).flatten(1), dim=1)


def run_pretraining(args: argparse.Namespace) -> None:
    if (args.train_files <= 0 or args.validation_files <= 0 or args.validation_limit <= 0
            or args.epochs <= 0 or args.accumulation_steps <= 0 or args.log_every <= 0
            or args.max_context_events <= 0 or args.micro_batch_size <= 0):
        raise ValueError("File counts, epochs, accumulation, micro-batch size, event cap and log interval must be positive")
    if any(not math.isfinite(v) or v <= 0 for v in (args.learning_rate, args.head_learning_rate)):
        raise ValueError("Learning rates must be finite and positive")
    if not math.isfinite(args.class_loss_weight) or args.class_loss_weight < 0:
        raise ValueError("class-loss-weight must be finite and non-negative")
    if args.objective == "joint" and args.class_loss_weight == 0:
        raise ValueError("Joint adaptation requires a positive class-loss-weight")
    if args.objective in ("joint", "probe") and not (args.class_labels or args.filename_class_labels):
        raise ValueError("Supervision requires --class-labels CSV or explicit --filename-class-labels")
    if args.distributed:
        if args.device or not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
            raise ValueError("--distributed requires torchrun with CUDA and no --device")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
        try:
            _run(args, device, dist.get_rank(), dist.get_world_size())
        finally:
            dist.destroy_process_group()
    else:
        _run(args, torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")), 0, 1)


def _run(args: argparse.Namespace, device: torch.device, rank: int, world: int) -> None:
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new output directory")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = {}
    if args.encoder_checkpoint:
        config = json.loads((Path(args.encoder_checkpoint) / "config.json").read_text())
    saved_sensor_size = config.get("f3_sensor_size") if args.encoder_checkpoint else DEFAULT_F3_SENSOR_SIZE
    sensor_size = tuple(saved_sensor_size) if saved_sensor_size is not None else None
    extractor = F3FeatureExtractor(
        device, args.f3_model, preserve_aspect_ratio=False, reverse_time=True, center_sensor=True,
        sensor_size=sensor_size,
    )
    model = extractor.model
    if model.T != 20:
        raise ValueError("F3 pilot requires a 20-bin prediction head")
    if args.encoder_checkpoint:
        from event_llm.baselines import load_finetuned_f3

        if not config.get("f3_adapted", False):
            raise ValueError("--encoder-checkpoint requires an adapted F3 checkpoint")
        for key, value in (("f3_model", args.f3_model), ("f3_reverse_time", True), ("f3_center_sensor", True)):
            if config.get(key) != value:
                raise ValueError(f"Initial encoder checkpoint {key} does not match pilot preprocessing")
        load_finetuned_f3(extractor, config, Path(args.encoder_checkpoint))
    if rank == 0:
        print("Preparing pilot split and checking event clips...", flush=True)
    shared = [_prepare_split(args, model.w, model.h, sensor_size) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared, src=0, device=device)
    train, validation, labels, manifest = shared[0]
    if args.encoder_checkpoint:
        for key in ("test_sha256", "validation_ids_sha256"):
            if config.get(key) != manifest[key]:
                raise ValueError(f"Initial encoder checkpoint {key} does not match the held-out split")
    classes = sorted({labels[e.event_data] for e in train} - {""})
    indices = {label: i for i, label in enumerate(classes)}
    supervised = args.objective in ("joint", "probe")
    if supervised and len(classes) < 2:
        raise ValueError("Semantic training requires at least two training classes")
    if supervised and not any(labels[e.event_data] in indices for e in validation):
        raise ValueError("No validation class occurs in the training vocabulary")
    head = torch.nn.Linear(model.feature_size * 16, len(classes)).to(device) if supervised else None
    frozen = args.objective == "probe"
    model.requires_grad_(not frozen)
    model.return_logits = True
    model.return_feat = True
    model.eval()
    forward_model = F3PredictionBatch(model) if args.micro_batch_size > 1 else model
    parameters = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": parameters, "lr": args.learning_rate}] if parameters else []
    if head is not None:
        groups.append({"params": list(head.parameters()), "lr": args.head_learning_rate})
    optimizer = torch.optim.AdamW(groups)
    total_steps = args.epochs * math.ceil(len(train) / args.accumulation_steps)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1, end_factor=0.1, total_iters=total_steps)
    trainable = parameters + (list(head.parameters()) if head is not None else [])
    if world > 1:
        for parameter in trainable:
            dist.broadcast(parameter.data, src=0)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest["statistics"]), flush=True)
        print(f"objective={args.objective} classes={len(classes)} train_files={len(train)} "
              f"validation_files={len(validation)}", flush=True)
        if manifest["skipped"]:
            print(f"Skipped {len(manifest['skipped'])} unusable clips; reasons are in manifest.json", flush=True)
        if args.filename_class_labels:
            print("Using weak filename-derived labels, not manually verified semantic labels.", flush=True)
    best = math.inf

    def sample_batch(
        examples: list[Example], root: Path, backward: bool,
    ) -> tuple[torch.Tensor, list[list[float]]]:
        pairs = [
            make_prediction_pair(
                load_event_stream(resolve_event_path(root, example.event_data)), model.w, model.h,
                args.max_context_events, sensor_size,
            ) for example in examples
        ]
        points = torch.from_numpy(np.concatenate([pair.context for pair in pairs])).to(device)
        counts = torch.tensor([len(pair.context) for pair in pairs], device=device)
        if backward and not frozen:
            logits, features = checkpoint(forward_model, points, counts, use_reentrant=False)
        else:
            with torch.no_grad():
                logits, features = forward_model(points, counts)
        losses = []
        rows = []
        for i, (example, pair) in enumerate(zip(examples, pairs)):
            prediction_logits = logits[i:i + 1].float()
            target, valid = prediction_target(pair, model.w, model.h, device)
            predictive_loss = voxel_focal_loss(prediction_logits, target, valid)
            loss = predictive_loss if not frozen else predictive_loss.detach() * 0
            class_loss = 0.0
            correct = top5 = labeled = 0
            class_index = indices.get(labels[example.event_data])
            if head is not None and class_index is not None:
                prediction = head(_descriptor(features[i:i + 1], pair, model.w, model.h))
                ce = F.cross_entropy(prediction, torch.tensor([class_index], device=device))
                loss = loss + ce * (1 if frozen else args.class_loss_weight)
                class_loss = ce.detach().item()
                choices = prediction[0].topk(min(5, len(classes))).indices.tolist()
                correct, top5, labeled = int(class_index == choices[0]), int(class_index in choices), 1
            with torch.no_grad():
                active = prediction_logits > 0
                mask = valid.unsqueeze(-1)
                positive = target.bool()
                tp = (active & positive & mask).sum().item()
                fp = (active & ~positive & mask).sum().item()
                fn = (~active & positive & mask).sum().item()
            losses.append(loss)
            rows.append([predictive_loss.detach().item(), class_loss, correct, top5, labeled, tp, fp, fn])
        return torch.stack(losses).mean(), rows

    def validate(epoch: int) -> dict[str, object]:
        model.eval()
        if head is not None:
            head.eval()
        totals = torch.zeros(9, dtype=torch.float64, device=device)
        class_totals = torch.zeros(len(classes), 2, dtype=torch.float64, device=device)
        root = Path(args.validation_data_root or args.data_root)
        local_validation = validation[rank::world]
        if rank == 0:
            print(f"epoch={epoch} starting validation ({len(validation)} files globally)...", flush=True)
        with torch.no_grad():
            for start in range(0, len(local_validation), args.micro_batch_size):
                batch = local_validation[start:start + args.micro_batch_size]
                _, rows = sample_batch(batch, root, False)
                for example, values in zip(batch, rows):
                    totals += torch.tensor([*values, 1], device=device)
                    index = indices.get(labels[example.event_data])
                    if head is not None and index is not None:
                        class_totals[index] += torch.tensor([values[2], 1], device=device)
                step = start // args.micro_batch_size + 1
                if rank == 0 and (step == 1 or step % args.log_every == 0):
                    print(f"epoch={epoch} validation rank0_files="
                          f"{start + len(batch)}/{len(local_validation)}", flush=True)
        if world > 1:
            dist.all_reduce(totals)
            if len(classes):
                dist.all_reduce(class_totals)
        pred, ce, correct, top5, labeled, tp, fp, fn, count = totals.tolist()
        if not math.isfinite(pred) or not math.isfinite(ce):
            raise RuntimeError("Nonfinite F3 validation loss")
        represented = class_totals[:, 1] > 0
        return {
            "epoch": epoch, "validation_prediction_loss": pred / count,
            "validation_event_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "validation_class_loss": ce / labeled if labeled else None,
            "validation_class_top1": correct / labeled if labeled else None,
            "validation_class_top5": top5 / labeled if labeled else None,
            "validation_class_balanced_top1": (
                (class_totals[represented, 0] / class_totals[represented, 1]).mean().item()
                if represented.any() else None
            ),
            "validation_known_class_files": int(labeled),
            "validation_files": int(count),
            "validation_represented_classes": int(represented.sum()),
        }

    def save(epoch: int, metrics: dict[str, object]) -> None:
        state_file = output / "f3.pt.tmp"
        torch.save(model.state_dict(), state_file)
        state_file.replace(output / "f3.pt")
        identity = hashlib.sha256((output / "f3.pt").read_bytes()).hexdigest()
        if head is not None:
            torch.save(head.state_dict(), output / "classifier.pt")
        config = {
            "stage": "f3-pretraining", "f3_model": args.f3_model, "window_ms": 20,
            "f3_reverse_time": True, "f3_center_sensor": True, "f3_adapted": not frozen or bool(args.encoder_checkpoint),
            "f3_sensor_size": sensor_size,
            "f3_checkpoint_sha256": identity, "class_names": classes,
            "test_sha256": manifest["test_sha256"], "validation_ids_sha256": manifest["validation_ids_sha256"],
            "train_events_sha256": _digest(manifest["train_events"]),
            "epoch": epoch, "objective": args.objective, "arguments": vars(args), "metrics": metrics,
        }
        temporary = output / "config.json.tmp"
        temporary.write_text(json.dumps(config, indent=2) + "\n")
        temporary.replace(output / "config.json")

    baseline = validate(0)
    if rank == 0:
        save(0, baseline)
        (output / "metrics.jsonl").write_text(json.dumps(baseline) + "\n")
        print(json.dumps(baseline), flush=True)
    best = float(baseline["validation_class_loss"] if frozen else baseline["validation_prediction_loss"])
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train(not frozen)
        if head is not None:
            head.train()
        shuffled = list(train)
        random.Random(args.seed + epoch).shuffle(shuffled)
        for start in range(0, len(shuffled), args.accumulation_steps):
            group = shuffled[start:start + args.accumulation_steps]
            optimizer.zero_grad(set_to_none=True)
            local_group = group[rank::world]
            for batch_start in range(0, len(local_group), args.micro_batch_size):
                batch = local_group[batch_start:batch_start + args.micro_batch_size]
                loss, _ = sample_batch(batch, Path(args.data_root), True)
                if not loss.requires_grad:
                    raise ValueError("Probe training encountered a file without a training class")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss for {[e.event_data for e in batch]}")
                (loss * (len(batch) / len(group))).backward()
            if world > 1:
                for parameter in trainable:
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    dist.all_reduce(parameter.grad)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step = start // args.accumulation_steps + 1
            if rank == 0 and (step == 1 or step % args.log_every == 0):
                print(f"epoch={epoch} files={min(start + len(group), len(train))}/{len(train)} "
                      f"seconds={time.monotonic() - started:.1f} lr={optimizer.param_groups[0]['lr']:.3g}"
                      f" rank0_gpu_peak_gib={torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == 'cuda' else 0:.2f}",
                      flush=True)
        metrics = validate(epoch)
        metrics["elapsed_seconds"] = time.monotonic() - started
        criterion = float(metrics["validation_class_loss"] if frozen else metrics["validation_prediction_loss"])
        if rank == 0:
            with (output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            if criterion < best:
                save(epoch, metrics)
        best = min(best, criterion)
