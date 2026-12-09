from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import torch

from event_llm.baselines import (
    F3CLIPFeatureCache, F3CLIPFeatureExtractor, build_adapter, build_extractor, load_finetuned_f3,
)
from event_llm.data import (
    event_class_id,
    load_eventgpt_examples,
    read_reviewed_examples,
    select_train_validation_examples,
)
from event_llm.models import (
    FeatureCache, FeatureTensor, GroundedEventAdapter, NemotronLanguageModel,
    ResamplerEventAdapter, move_feature_tensor, stack_feature_tensors,
)


def _token_f1(prediction: str, reference: str) -> float:
    predicted = re.findall(r"\w+", prediction.lower())
    expected = re.findall(r"\w+", reference.lower())
    if not predicted or not expected:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected))


def _class_correct(
    adapter: torch.nn.Module, indices: dict[str, int], event_data: str,
    features: FeatureTensor, mask: FeatureTensor, device: torch.device,
) -> tuple[bool, bool] | None:
    target = indices.get(event_class_id(event_data))
    if target is None:
        return None
    if not isinstance(adapter, (GroundedEventAdapter, ResamplerEventAdapter)):
        raise ValueError("Checkpoint has event classes but no event classifier")
    logits = adapter.classify(
        move_feature_tensor(features, device, floating=True, batch=True),
        move_feature_tensor(mask, device, batch=True),
    )[0]
    top = logits.topk(min(5, logits.numel())).indices.tolist()
    return target == top[0], target in top


def _zero_features(features: FeatureTensor) -> FeatureTensor:
    if isinstance(features, tuple):
        return torch.zeros_like(features[0]), torch.zeros_like(features[1])
    return torch.zeros_like(features)


def _shuffle_windows(
    features: FeatureTensor, mask: FeatureTensor,
) -> tuple[FeatureTensor, FeatureTensor, list[int]] | None:
    if isinstance(features, tuple) != isinstance(mask, tuple):
        raise ValueError("Features and window masks must have matching structures")
    feature_parts = features if isinstance(features, tuple) else (features,)
    mask_parts = mask if isinstance(mask, tuple) else (mask,)
    windows = mask_parts[0].numel()
    if any(part.ndim != 1 or part.numel() != windows for part in mask_parts):
        raise ValueError("Window masks must be one-dimensional and have matching lengths")
    if any(part.ndim == 0 or part.shape[0] != windows for part in feature_parts):
        raise ValueError("Feature windows must match their masks")
    valid = torch.stack([part.detach().to(device="cpu", dtype=torch.bool) for part in mask_parts]).any(dim=0)
    indices = valid.nonzero(as_tuple=True)[0]
    if indices.numel() < 2:
        return None
    permutation = torch.arange(windows)
    permutation[indices] = indices.roll(1)

    def reorder(part: torch.Tensor) -> torch.Tensor:
        return part.index_select(0, permutation.to(part.device))

    if isinstance(features, tuple) and isinstance(mask, tuple):
        shuffled_features: FeatureTensor = (reorder(features[0]), reorder(features[1]))
        shuffled_mask: FeatureTensor = (reorder(mask[0]), reorder(mask[1]))
    else:
        assert isinstance(features, torch.Tensor) and isinstance(mask, torch.Tensor)
        shuffled_features = reorder(features)
        shuffled_mask = reorder(mask)
    return shuffled_features, shuffled_mask, permutation.tolist()


def _condition_losses(
    lm: NemotronLanguageModel,
    adapter: torch.nn.Module,
    conditions: dict[str, tuple[FeatureTensor, FeatureTensor]],
    question: str,
    answer: str,
    mode: str,
    eps: float,
    draws: int,
    block_size: int | None = None,
    global_answer_tokens: bool = False,
) -> dict[str, float]:
    if mode == "autoregressive":
        return {
            name: lm.loss(adapter, features, mask, question, answer).item()
            for name, (features, mask) in conditions.items()
        }
    losses: dict[str, list[float]] = {name: [] for name in conditions}
    for _ in range(draws):
        noise = lm.sample_diffusion_noise(answer, eps=eps)
        block_index = None
        if block_size is not None:
            blocks = (noise[1].shape[1] + block_size - 1) // block_size
            block_index = int(torch.randint(blocks, ()).item())
        for name, (features, mask) in conditions.items():
            if global_answer_tokens:
                sums, counts = lm.batch_diffusion_loss_stats(
                    adapter, stack_feature_tensors([features]), stack_feature_tensors([mask]),
                    [question], [answer], eps=eps, noises=[noise],
                    block_size=block_size,
                    block_indices=[block_index] if block_index is not None else None,
                )
                loss = sums[0] / counts[0]
            elif block_size is None:
                loss = lm.diffusion_loss(
                    adapter, features, mask, question, answer, eps=eps, noise=noise,
                )
            else:
                loss = lm.batch_diffusion_losses(
                    adapter, stack_feature_tensors([features]), stack_feature_tensors([mask]),
                    [question], [answer], eps=eps, noises=[noise],
                    block_size=block_size, block_indices=[block_index],
                )[0]
            losses[name].append(loss.item())
    return {name: statistics.mean(values) for name, values in losses.items()}


def run(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    test_file = Path(args.test_jsonl)
    checkpoint = Path(args.checkpoint)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    backend = config.get("backend", "f3")
    checkpoint_mode = config.get("mode", "autoregressive")
    if backend not in ("f3", "clip", "f3-clip", "event-clip"):
        raise ValueError("Grounding validation supports F3, CLIP, F3-CLIP, and event-CLIP checkpoints")
    if checkpoint_mode not in ("autoregressive", "diffusion", "joint"):
        raise ValueError("Grounding validation supports autoregressive, diffusion, and joint checkpoints")
    generation_mode = getattr(args, "generation_mode", None)
    if generation_mode is not None and generation_mode not in ("autoregressive", "diffusion"):
        raise ValueError(f"Unknown generation mode: {generation_mode!r}")
    mode = generation_mode or (
        "diffusion" if checkpoint_mode == "joint" else checkpoint_mode
    )
    fused_branch = {"f3-clip": "f3", "event-clip": "event"}.get(backend)
    if hashlib.sha256(test_file.read_bytes()).hexdigest() != config["test_sha256"]:
        raise ValueError("The fixed test file differs from the training checkpoint")
    examples = load_eventgpt_examples(Path(args.annotations))
    test = read_reviewed_examples(test_file, expected_count=args.test_count)
    validation_root = args.validation_data_root or config.get("validation_data_root")
    _, validation, _ = select_train_validation_examples(
        examples, test, root, config["train_limit"], config["validation_limit"],
        config["validation_fraction"], config["seed"],
        validation_data_root=Path(validation_root) if validation_root else None,
    )
    digest = hashlib.sha256(json.dumps([e.id for e in validation]).encode()).hexdigest()
    if digest != config["validation_ids_sha256"]:
        raise ValueError("Reconstructed validation split does not match checkpoint")
    if args.count < 2 or args.count > len(validation):
        raise ValueError("count must be at least 2 and no greater than the validation set")
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive")
    noise_draws = getattr(args, "diffusion_noise_draws", 4)
    if noise_draws <= 0:
        raise ValueError("diffusion-noise-draws must be positive")
    diffusion_eps = config.get("diffusion_eps", 1e-3)
    training_block_size = config.get("diffusion_training_block_size")
    global_answer_tokens = config.get("diffusion_loss_normalization") == "global_answer_tokens"
    validation = validation[:args.count]
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a different --output-dir")
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    extractor = build_extractor(config, device)
    load_finetuned_f3(extractor, config, checkpoint)
    cache_root = Path(validation_root) if validation_root else root
    if isinstance(extractor, F3CLIPFeatureExtractor):
        cache = F3CLIPFeatureCache(extractor, cache_root, Path(args.cache_dir), enabled=True)
    else:
        cache = FeatureCache(extractor, cache_root, Path(args.cache_dir),
                             enabled=not config.get("f3_finetuned", False))
    lm = NemotronLanguageModel(config["lm_model"], device)
    adapter = build_adapter(config).to(device)
    state = torch.load(checkpoint / "adapter.pt", map_location=device, weights_only=True)
    adapter.load_state_dict(state, strict=True)
    adapter.eval()
    class_indices = {name: index for index, name in enumerate(config.get("event_class_names", []))}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.inference_mode(), (output / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for i, example in enumerate(validation):
            j = (i + 1) % len(validation)
            while (validation[j].event_data.removeprefix("event_npy/")
                   == example.event_data.removeprefix("event_npy/") and j != i):
                j = (j + 1) % len(validation)
            if j == i:
                raise ValueError("Cannot swap events: all examples use the same event")
            features, mask = cache.get(example)
            swapped, swapped_mask = cache.get(validation[j])
            event_rms, text_rms = lm.embedding_rms(adapter, features, mask, example.question)
            generate = lm.generate_diffusion if mode == "diffusion" else lm.generate
            prediction, _, _ = generate(
                adapter, features, mask, example.question, max_new_tokens=args.max_new_tokens,
                **({"block_size": training_block_size, "ar_seed": False}
                   if mode == "diffusion" and training_block_size is not None else {}),
            )
            conditions = {
                "matched_loss": (features, mask),
                "swapped_loss": (swapped, swapped_mask),
                "zero_loss": (_zero_features(features), mask),
            }
            temporal = _shuffle_windows(features, mask)
            if temporal is not None:
                conditions["temporal_shuffled_loss"] = (temporal[0], temporal[1])
            if fused_branch is not None:
                if not (isinstance(features, tuple) and isinstance(mask, tuple)
                        and isinstance(swapped, tuple) and isinstance(swapped_mask, tuple)):
                    raise ValueError("Fused CLIP validation requires paired features and masks")
                conditions[f"swapped_{fused_branch}_loss"] = (
                    (swapped[0], features[1]), (swapped_mask[0], mask[1]),
                )
                conditions["swapped_clip_loss"] = (
                    (features[0], swapped[1]), (mask[0], swapped_mask[1]),
                )
            losses = _condition_losses(
                lm, adapter, conditions, example.question, example.answer,
                mode, diffusion_eps, noise_draws, training_block_size, global_answer_tokens,
            )
            row = {
                "id": example.id, "event_data": example.event_data,
                "swapped_event_data": validation[j].event_data,
                "category": example.category or "validation",
                "question": example.question, "reference": example.answer, "prediction": prediction,
                **losses,
                "temporal_shuffled_loss": losses.get("temporal_shuffled_loss"),
                "temporal_permutation": temporal[2] if temporal is not None else None,
                "token_f1": _token_f1(prediction, example.answer),
                "event_embedding_rms": event_rms, "text_embedding_rms": text_rms,
                "event_to_text_rms_ratio": event_rms / text_rms,
            }
            if fused_branch is not None:
                row["swapped_both_loss"] = losses["swapped_loss"]
            if class_indices:
                correct = _class_correct(adapter, class_indices, example.event_data, features, mask, device)
                row["class_top1"] = correct[0] if correct is not None else None
                row["class_top5"] = correct[1] if correct is not None else None
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 16 == 0 or i == 0 or i + 1 == len(validation):
                print(f"validation {i + 1}/{len(validation)}", flush=True)
    metrics = {
        "examples": len(rows),
        "mode": mode,
        "diffusion_noise_draws": noise_draws if mode == "diffusion" else None,
        "diffusion_eps": diffusion_eps if mode == "diffusion" else None,
        "diffusion_loss_normalization": (
            "per_answer_tokens_block_corrected" if mode == "diffusion" and global_answer_tokens
            else "eligible_block_tokens" if mode == "diffusion" and training_block_size is not None
            else "eligible_answer_tokens" if mode == "diffusion" else None
        ),
        "validation_ids_sha256": digest,
        "matched_loss": statistics.mean(row["matched_loss"] for row in rows),
        "swapped_loss": statistics.mean(row["swapped_loss"] for row in rows),
        "zero_loss": statistics.mean(row["zero_loss"] for row in rows),
        "matched_better_fraction": statistics.mean(
            row["matched_loss"] < row["swapped_loss"] for row in rows
        ),
        "median_swapped_minus_matched_loss": statistics.median(
            row["swapped_loss"] - row["matched_loss"] for row in rows
        ),
        "token_f1": statistics.mean(row["token_f1"] for row in rows),
        "unique_prediction_fraction": len({row["prediction"] for row in rows}) / len(rows),
        "mean_event_embedding_rms": statistics.mean(row["event_embedding_rms"] for row in rows),
        "mean_text_embedding_rms": statistics.mean(row["text_embedding_rms"] for row in rows),
        "mean_event_to_text_rms_ratio": statistics.mean(row["event_to_text_rms_ratio"] for row in rows),
    }
    ablations = ["temporal_shuffled"]
    if fused_branch is not None:
        ablations.extend((f"swapped_{fused_branch}", "swapped_clip", "swapped_both"))
    for ablation in ablations:
        valid_rows = [row for row in rows if row[f"{ablation}_loss"] is not None]
        metrics[f"{ablation}_examples"] = len(valid_rows)
        metrics[f"{ablation}_loss"] = (
            statistics.mean(row[f"{ablation}_loss"] for row in valid_rows) if valid_rows else None
        )
        metrics[f"{ablation}_matched_better_fraction"] = (
            statistics.mean(row["matched_loss"] < row[f"{ablation}_loss"] for row in valid_rows)
            if valid_rows else None
        )
        metrics[f"median_{ablation}_minus_matched_loss"] = (
            statistics.median(row[f"{ablation}_loss"] - row["matched_loss"] for row in valid_rows)
            if valid_rows else None
        )
    if class_indices:
        classified = [row for row in rows if row["class_top1"] is not None]
        metrics["event_class_examples"] = len(classified)
        metrics["event_class_top1"] = statistics.mean(row["class_top1"] for row in classified) if classified else None
        metrics["event_class_top5"] = statistics.mean(row["class_top5"] for row in classified) if classified else None
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare matched and shuffled validation event features.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default="cache/f3")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--validation-data-root", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--generation-mode", choices=("autoregressive", "diffusion"), default=None,
        help="Override the checkpoint's decoding and loss mode; joint checkpoints default to diffusion",
    )
    parser.add_argument("--diffusion-noise-draws", type=int, default=4)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
