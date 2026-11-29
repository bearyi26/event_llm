from __future__ import annotations

import argparse
import getpass
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from event_llm.scoring import GEMINI_BASE_URL, OpenAICompatibleScorer


def load_predictions(path: Path) -> list[dict[str, Any]]:
    predictions = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            fields = ("id", "category", "question", "reference", "prediction")
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) for field in fields
            ):
                raise ValueError(f"Line {line_number} must contain string fields: {', '.join(fields)}")
            if not all(row[field].strip() for field in fields if field != "prediction"):
                raise ValueError(f"Line {line_number} contains an empty required field")
            if row["id"] in seen:
                raise ValueError(f"Duplicate prediction ID on line {line_number}: {row['id']}")
            seen.add(row["id"])
            predictions.append(row)
    if not predictions:
        raise ValueError(f"No predictions found in {path}")
    return predictions


def score_predictions(
    predictions: list[dict[str, Any]],
    scorer: OpenAICompatibleScorer,
    scores_path: Path,
) -> list[dict[str, Any]]:
    judgments: list[dict[str, Any]] = []
    score_sum = 0.0
    print(f"Scoring {len(predictions)} predictions with {scorer.model}...", flush=True)
    with scores_path.open("w", encoding="utf-8") as scores_file:
        for index, row in enumerate(predictions, 1):
            judgment = scorer.score(row["question"], row["reference"], row["prediction"])
            row["llm_score"] = judgment["score"]
            row["llm_reason"] = judgment["reason"]
            judgments.append(judgment)
            score_sum += float(judgment["score"])
            running_mean = score_sum / index
            score_record = {
                "index": index,
                "total": len(predictions),
                "id": row["id"],
                "category": row["category"],
                "llm_score": judgment["score"],
                "llm_reason": judgment["reason"],
                "running_mean_llm_score": running_mean,
            }
            scores_file.write(json.dumps(score_record, ensure_ascii=False) + "\n")
            scores_file.flush()
            print(
                f"[score {index}/{len(predictions)}] id={row['id']} "
                f"category={row['category']} score={judgment['score']}/5 "
                f"running_mean={running_mean:.2f}",
                flush=True,
            )
    return judgments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score previously generated answers without a GPU or event dataset."
    )
    parser.add_argument("--input", type=Path, required=True, help="Existing predictions JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("scoring-results"))
    parser.add_argument("--model", default=None, help="Override the scorer model")
    parser.add_argument("--base-url", default=None, help="Override the OpenAI-compatible endpoint")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--prompt-api-key", action="store_true",
        help="Prompt privately for a Gemini API key rather than using an environment variable",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    predictions = load_predictions(args.input)
    for name in ("scores.jsonl", "scored_predictions.jsonl", "score_metrics.json"):
        if (args.output_dir / name).exists():
            raise FileExistsError(
                f"{args.output_dir / name} already exists; choose a different --output-dir"
            )
    api_key = None
    base_url = args.base_url
    if args.prompt_api_key:
        api_key = getpass.getpass("Gemini API key: ").strip()
        if not api_key:
            parser.error("API key must not be empty")
        base_url = base_url or GEMINI_BASE_URL
    scorer = OpenAICompatibleScorer(
        model=args.model, base_url=base_url, api_key=api_key, timeout_seconds=args.timeout,
    )
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        judgments = score_predictions(predictions, scorer, args.output_dir / "scores.jsonl")
    finally:
        scorer.close()

    scores_by_category: dict[str, list[int]] = defaultdict(list)
    for row in predictions:
        scores_by_category[row["category"]].append(row["llm_score"])
    metrics = {
        "examples": len(predictions),
        "scorer_model": scorer.model,
        "scorer_base_url": scorer.base_url,
        "mean_llm_score": fmean(float(item["score"]) for item in judgments),
        "categories": {
            category: {"examples": len(scores), "mean_llm_score": fmean(scores)}
            for category, scores in scores_by_category.items()
        },
    }
    predictions_path = args.output_dir / "scored_predictions.jsonl"
    temporary_predictions = predictions_path.with_suffix(".jsonl.tmp")
    with temporary_predictions.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_predictions.replace(predictions_path)
    metrics_path = args.output_dir / "score_metrics.json"
    temporary_metrics = metrics_path.with_suffix(".json.tmp")
    temporary_metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    temporary_metrics.replace(metrics_path)
    print(f"Saved scored predictions to {predictions_path}")
    print(f"Saved scoring metrics to {metrics_path}")


if __name__ == "__main__":
    main()
