from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import torch

from event_llm.baselines import build_adapter, build_extractor, load_finetuned_f3
from event_llm.data import (
    event_class_id,
    load_eventgpt_examples,
    read_reviewed_examples,
    select_train_validation_examples,
)
from event_llm.models import (
    FeatureCache, GroundedEventAdapter, NemotronLanguageModel, ResamplerEventAdapter,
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
    features: torch.Tensor, mask: torch.Tensor, device: torch.device,
) -> tuple[bool, bool] | None:
    target = indices.get(event_class_id(event_data))
    if target is None:
        return None
    if not isinstance(adapter, (GroundedEventAdapter, ResamplerEventAdapter)):
        raise ValueError("Checkpoint has event classes but no event classifier")
    logits = adapter.classify(features.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))[0]
    top = logits.topk(min(5, logits.numel())).indices.tolist()
    return target == top[0], target in top


def run(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    test_file = Path(args.test_jsonl)
    checkpoint = Path(args.checkpoint)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if config.get("backend", "f3") != "f3" or config.get("mode", "autoregressive") != "autoregressive":
        raise ValueError("Grounding validation currently supports autoregressive F3 checkpoints")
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
    validation = validation[:args.count]
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a different --output-dir")
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    extractor = build_extractor(config, device)
    load_finetuned_f3(extractor, config, checkpoint)
    cache = FeatureCache(extractor, Path(validation_root) if validation_root else root,
                         Path(args.cache_dir), enabled=not config.get("f3_finetuned", False))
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
            while validation[j].event_data == example.event_data and j != i:
                j = (j + 1) % len(validation)
            if j == i:
                raise ValueError("Cannot swap events: all examples use the same event")
            features, mask = cache.get(example)
            swapped, swapped_mask = cache.get(validation[j])
            event_rms, text_rms = lm.embedding_rms(adapter, features, mask, example.question)
            prediction, _, _ = lm.generate(
                adapter, features, mask, example.question, max_new_tokens=args.max_new_tokens
            )
            matched_loss = lm.loss(adapter, features, mask, example.question, example.answer).item()
            swapped_loss = lm.loss(
                adapter, swapped, swapped_mask, example.question, example.answer
            ).item()
            zero_loss = lm.loss(
                adapter, torch.zeros_like(features), mask, example.question, example.answer
            ).item()
            row = {
                "id": example.id, "event_data": example.event_data,
                "swapped_event_data": validation[j].event_data,
                "category": example.category or "validation",
                "question": example.question, "reference": example.answer, "prediction": prediction,
                "matched_loss": matched_loss, "swapped_loss": swapped_loss, "zero_loss": zero_loss,
                "token_f1": _token_f1(prediction, example.answer),
                "event_embedding_rms": event_rms, "text_embedding_rms": text_rms,
                "event_to_text_rms_ratio": event_rms / text_rms,
            }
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
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
