from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from event_llm.data import (
    load_eventgpt_examples,
    read_reviewed_examples,
    select_train_validation_examples,
)
from event_llm.models import (
    DEFAULT_F3_MODEL,
    DEFAULT_LM_MODEL,
    EventAdapter,
    F3FeatureExtractor,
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
    adapter: EventAdapter,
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
    train_examples, validation_examples, missing_count = select_train_validation_examples(
        examples,
        test_examples,
        data_root,
        train_count=args.train_limit,
        validation_count=args.validation_limit,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    if missing_count:
        print(
            f"Skipped {missing_count} annotation rows whose event files are not yet "
            "downloaded; the requested train/validation counts were still available."
        )
    print(
        f"Training examples: {len(train_examples)}; "
        f"validation examples: {len(validation_examples)}; "
        f"fixed test examples: {len(test_examples)}"
    )

    device = torch.device(
        args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    extractor = F3FeatureExtractor(
        device=device,
        model_name=args.f3_model,
        window_ms=args.window_ms,
        max_windows=args.max_windows,
        pool_size=args.pool_size,
    )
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
    adapter = EventAdapter(**adapter_config).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "train_metrics.jsonl"
    best_validation_loss = float("inf")
    model_config = {
        **adapter_config,
        "f3_model": args.f3_model,
        "lm_model": args.lm_model,
        "window_ms": args.window_ms,
        "seed": args.seed,
    }

    with metrics_file.open("w", encoding="utf-8") as metrics_handle:
        for epoch in range(1, args.epochs + 1):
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
                for example in group:
                    features, window_mask = feature_cache.get(example)
                    loss = language_model.loss(
                        adapter,
                        features,
                        window_mask,
                        example.question,
                        example.answer,
                    )
                    (loss / len(group)).backward()
                    train_losses.append(float(loss.detach().item()))
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.max_grad_norm)
                optimizer.step()

            validation_loss: float | None = None
            if validation_examples:
                adapter.eval()
                validation_losses: list[float] = []
                with torch.no_grad():
                    for example in validation_examples:
                        features, window_mask = feature_cache.get(example)
                        loss = language_model.loss(
                            adapter,
                            features,
                            window_mask,
                            example.question,
                            example.answer,
                        )
                        validation_losses.append(float(loss.item()))
                validation_loss = sum(validation_losses) / len(validation_losses)

            mean_train_loss = sum(train_losses) / len(train_losses)
            elapsed = time.perf_counter() - epoch_started
            record = {
                "epoch": epoch,
                "train_loss": mean_train_loss,
                "validation_loss": validation_loss,
                "elapsed_seconds": elapsed,
            }
            metrics_handle.write(json.dumps(record) + "\n")
            metrics_handle.flush()
            print(
                f"epoch={epoch} train_loss={mean_train_loss:.4f} "
                f"validation_loss={validation_loss if validation_loss is not None else 'n/a'} "
                f"seconds={elapsed:.1f}"
            )

            is_best = validation_loss is None or validation_loss < best_validation_loss
            if is_best:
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

    print(f"Saved adapter checkpoint to {output_dir / 'adapter.pt'}")

