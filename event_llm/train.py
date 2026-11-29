from __future__ import annotations

import hashlib
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from event_llm.data import (
    load_eventgpt_examples,
    read_reviewed_examples,
    select_train_validation_examples,
)
from event_llm.baselines import build_adapter, build_extractor
from event_llm.models import (
    FeatureCache,
    NemotronLanguageModel,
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
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_tmp = output_dir / "adapter.pt.tmp"
    torch.save(adapter.state_dict(), state_tmp)
    state_tmp.replace(output_dir / "adapter.pt")
    config_payload = {
        **config,
        "epoch": epoch,
        "validation_loss": validation_loss,
    }
    config_tmp = output_dir / "config.json.tmp"
    config_tmp.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    config_tmp.replace(output_dir / "config.json")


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
    if args.epochs <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("epochs and gradient_accumulation_steps must be positive")
    if args.mode == "diffusion" and args.backend != "f3":
        raise ValueError("The diffusion comparison uses the F3 encoder")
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
            f"fixed test examples: {len(test_examples)}"
        )
    extractor_config = {
        "backend": args.backend,
        "f3_model": args.f3_model,
        "clip_model": args.clip_model,
        "window_ms": args.window_ms,
        "max_windows": args.max_windows,
        "pool_size": args.pool_size,
    }
    extractor = build_extractor(extractor_config, device)
    feature_cache = FeatureCache(
        extractor,
        data_root,
        Path(args.cache_dir),
        enabled=not args.no_feature_cache,
    )
    language_model = NemotronLanguageModel(args.lm_model, device=device)

    first_features, _ = feature_cache.get(train_examples[0])
    adapter_config = {
        "feature_dim": int(first_features.shape[-1]),
        "lm_hidden_size": language_model.hidden_size,
        "max_windows": args.max_windows,
        "pool_size": args.pool_size,
        "adapter_hidden_size": args.adapter_hidden_size,
        "attention_heads": args.attention_heads,
        "transformer_layers": args.transformer_layers,
    }
    adapter = build_adapter({**extractor_config, **adapter_config}).to(device)
    if world_size > 1:
        for parameter in adapter.parameters():
            dist.broadcast(parameter.data, src=0)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate)
    default_dir = f"runs/{args.backend}_nemotron"
    if args.mode == "diffusion":
        default_dir += "_diffusion"
    output_dir = Path(args.output_dir or default_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "train_metrics.jsonl"
    best_validation_loss = float("inf")
    model_config = {
        **adapter_config,
        **extractor_config,
        "lm_model": args.lm_model,
        "seed": args.seed,
        "train_limit": args.train_limit,
        "validation_limit": args.validation_limit,
        "validation_fraction": args.validation_fraction,
        "epochs": args.epochs,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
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
    loss_fn = (
        language_model.diffusion_loss if args.mode == "diffusion" else language_model.loss
    )

    metrics_context = metrics_file.open("w", encoding="utf-8") if rank == 0 else nullcontext(None)
    with metrics_context as metrics_handle:
        for epoch in range(1, args.epochs + 1):
            if world_size > 1:
                dist.barrier()
            epoch_started = time.perf_counter()
            adapter.train()
            shuffled = list(train_examples)
            random.Random(args.seed + epoch).shuffle(shuffled)
            train_losses: list[float] = []

            for group_start in range(0, len(shuffled), args.gradient_accumulation_steps):
                group = shuffled[
                    group_start : group_start + args.gradient_accumulation_steps
                ]
                optimizer.zero_grad(set_to_none=True)
                for example in group[rank::world_size]:
                    features, window_mask = feature_cache.get(example)
                    loss = loss_fn(
                        adapter,
                        features,
                        window_mask,
                        example.question,
                        example.answer,
                    )
                    (loss / len(group)).backward()
                    train_losses.append(float(loss.detach().item()))
                if world_size > 1:
                    gradients = []
                    for parameter in adapter.parameters():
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
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.max_grad_norm)
                optimizer.step()

            validation_loss: float | None = None
            if validation_examples:
                adapter.eval()
                validation_losses: list[float] = []
                with torch.no_grad():
                    for example in validation_examples[rank::world_size]:
                        features, window_mask = feature_cache.get(example)
                        loss = loss_fn(
                            adapter,
                            features,
                            window_mask,
                            example.question,
                            example.answer,
                        )
                        validation_losses.append(float(loss.item()))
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
                    model_config,
                    epoch,
                    validation_loss,
                )

    if rank == 0:
        print(f"Saved adapter checkpoint to {output_dir / 'adapter.pt'}")

