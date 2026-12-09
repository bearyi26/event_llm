from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from event_llm.data import CATEGORIES, read_reviewed_examples, resolve_event_path
from event_llm.baselines import (
    F3CLIPFeatureCache, F3CLIPFeatureExtractor, VoxelAdapter,
    build_adapter, build_extractor, load_finetuned_f3,
)
from event_llm.models import (
    LEGACY_F3_MODEL,
    DEFAULT_LM_MODEL,
    FeatureCache,
    NemotronLanguageModel,
)
from event_llm.scoring import OpenAICompatibleScorer
from event_llm.score_predictions import score_predictions


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def run_evaluation(args: Any) -> None:
    test_file = Path(args.test_jsonl)
    if not test_file.is_file():
        raise FileNotFoundError(f"Reviewed test JSONL was not found: {test_file}")
    checkpoint_dir = Path(args.checkpoint)
    config_path = checkpoint_dir / "config.json"
    adapter_path = checkpoint_dir / "adapter.pt"
    if not config_path.is_file() or not adapter_path.is_file():
        raise FileNotFoundError(
            f"Expected both config.json and adapter.pt under {checkpoint_dir}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "test_sha256" in config:
        actual_test_hash = hashlib.sha256(test_file.read_bytes()).hexdigest()
        if actual_test_hash != config["test_sha256"]:
            raise ValueError("The test file differs from the fixed test set used for training")
    checkpoint_mode = config.get("mode", "autoregressive")
    if checkpoint_mode not in {"autoregressive", "diffusion", "joint"}:
        raise ValueError(f"Unknown checkpoint mode: {checkpoint_mode!r}")
    generation_mode = getattr(args, "generation_mode", None)
    if generation_mode is not None and generation_mode not in {"autoregressive", "diffusion"}:
        raise ValueError(f"Unknown generation mode: {generation_mode!r}")
    mode = generation_mode or (
        "diffusion" if checkpoint_mode == "joint" else checkpoint_mode
    )
    training_block_size = config.get("diffusion_training_block_size")
    block_size = (
        args.diffusion_block_size if args.diffusion_block_size is not None
        else training_block_size if training_block_size is not None else 32
    )
    seeding = getattr(args, "diffusion_seeding", "auto")
    ar_seed = seeding == "ar" or (seeding == "auto" and training_block_size is None)
    examples = read_reviewed_examples(test_file, expected_count=args.test_count)
    data_root = Path(args.data_root)
    for example in examples:
        event_file = resolve_event_path(data_root, example.event_data)
        if not event_file.is_file():
            raise FileNotFoundError(f"Test event file is missing: {event_file}")

    device = torch.device(
        args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    config.setdefault("f3_model", LEGACY_F3_MODEL)
    extractor = build_extractor(config, device)
    load_finetuned_f3(extractor, config, checkpoint_dir)
    if config.get("f3_finetuned", False) and args.use_feature_cache:
        raise ValueError("Feature caching is not supported for fine-tuned F3 checkpoints")
    cache_class = F3CLIPFeatureCache if isinstance(extractor, F3CLIPFeatureExtractor) else FeatureCache
    feature_cache = cache_class(
        extractor,
        data_root,
        Path(args.cache_dir),
        enabled=args.use_feature_cache,
    )
    language_model = NemotronLanguageModel(
        config.get("lm_model", DEFAULT_LM_MODEL),
        device=device,
    )
    adapter_config = {
        key: config[key]
        for key in (
            "feature_dim",
            "lm_hidden_size",
            "max_windows",
            "pool_size",
            "adapter_hidden_size",
            "attention_heads",
            "transformer_layers",
        )
    }
    if adapter_config["lm_hidden_size"] != language_model.hidden_size:
        raise ValueError("Checkpoint adapter dimension does not match the language model")
    adapter = build_adapter(config).to(device)
    state_dict = torch.load(adapter_path, map_location=device, weights_only=True)
    adapter.load_state_dict(state_dict, strict=True)
    adapter.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    predictions: list[dict[str, Any]] = []
    with predictions_path.open("w", encoding="utf-8") as predictions_file:
        for index, example in enumerate(examples, 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            event_started = time.perf_counter()
            features, window_mask = feature_cache.get(example)
            if isinstance(adapter, VoxelAdapter):
                with torch.inference_mode():
                    features = adapter.encode(features.unsqueeze(0).to(device))[0]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            event_seconds = time.perf_counter() - event_started

            generation_started = time.perf_counter()
            if mode == "diffusion":
                answer, generated_tokens, nfe = language_model.generate_diffusion(
                    adapter, features, window_mask, example.question,
                    max_new_tokens=args.max_new_tokens,
                    block_size=block_size,
                    steps=args.diffusion_steps,
                    threshold=getattr(args, "diffusion_confidence_threshold", 0.9),
                    ar_seed=ar_seed,
                )
            else:
                answer, generated_tokens, nfe = language_model.generate(
                    adapter, features, window_mask, example.question,
                    max_new_tokens=args.max_new_tokens,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            generation_seconds = time.perf_counter() - generation_started
            row = {
                "id": example.id,
                "event_data": example.event_data,
                "question": example.question,
                "reference": example.answer,
                "category": example.category,
                "prediction": answer,
                "event_processing_seconds": event_seconds,
                "generation_seconds": generation_seconds,
                "total_seconds": event_seconds + generation_seconds,
                "generated_tokens": generated_tokens,
                "nfe": nfe,
            }
            predictions.append(row)
            predictions_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            predictions_file.flush()
            print(
                f"[{index}/{len(examples)}] event={event_seconds:.3f}s "
                f"generation={generation_seconds:.3f}s tokens={generated_tokens}"
            )

    if args.use_feature_cache:
        print(
            "Warning: event-processing latency includes feature-cache lookup and is not "
            "a raw event-processing measurement."
        )

    metrics: dict[str, Any] = {
        "examples": len(predictions),
        "backend": config.get("backend", "f3"),
        "mode": mode,
        "max_new_tokens": args.max_new_tokens,
        "diffusion_block_size": block_size if mode == "diffusion" else None,
        "diffusion_steps": args.diffusion_steps if mode == "diffusion" else None,
        "diffusion_seeding": ("ar" if ar_seed else "none") if mode == "diffusion" else None,
        "diffusion_confidence_threshold": (
            getattr(args, "diffusion_confidence_threshold", 0.9) if mode == "diffusion" else None
        ),
        "mean_event_processing_seconds": _mean(
            [row["event_processing_seconds"] for row in predictions]
        ),
        "mean_generation_seconds": _mean(
            [row["generation_seconds"] for row in predictions]
        ),
        "mean_total_seconds": _mean([row["total_seconds"] for row in predictions]),
        "categories": {},
    }
    for category in CATEGORIES:
        category_rows = [row for row in predictions if row["category"] == category]
        metrics["categories"][category] = {
            "examples": len(category_rows),
            "mean_event_processing_seconds": _mean(
                [row["event_processing_seconds"] for row in category_rows]
            ),
            "mean_generation_seconds": _mean(
                [row["generation_seconds"] for row in category_rows]
            ),
            "mean_total_seconds": _mean([row["total_seconds"] for row in category_rows]),
        }

    if args.score:
        scorer = OpenAICompatibleScorer(
            model=args.scorer_model,
            base_url=args.scorer_base_url,
            timeout_seconds=args.scorer_timeout,
        )
        try:
            judgments = score_predictions(predictions, scorer, output_dir / "scores.jsonl")
            with predictions_path.open("w", encoding="utf-8") as predictions_file:
                for row in predictions:
                    predictions_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            metrics["mean_llm_score"] = _mean(
                [float(judgment["score"]) for judgment in judgments]
            )
            for category in CATEGORIES:
                category_scores = [
                    float(row["llm_score"])
                    for row in predictions
                    if row["category"] == category
                ]
                metrics["categories"][category]["mean_llm_score"] = _mean(category_scores)
        finally:
            scorer.close()

    metrics_path = output_dir / "metrics.json"
    temporary_path = metrics_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(metrics_path)
    print(f"Saved predictions to {predictions_path}")
    print(f"Saved metrics to {metrics_path}")

