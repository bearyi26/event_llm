from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _chart(
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    path: Path,
    phase_boundary: float | None = None,
    zero_line: bool = False,
    connect_points: bool = True,
) -> None:
    points = [point for _, _, values in series for point in values]
    if not points:
        raise ValueError(f"No data to plot for {title}")
    x_min, x_max = min(x for x, _ in points), max(x for x, _ in points)
    y_min, y_max = min(y for _, y in points), max(y for _, y in points)
    if zero_line:
        y_min, y_max = min(y_min, 0), max(y_max, 0)
    x_pad = 0.5 if x_min == x_max else 0
    y_pad = max((y_max - y_min) * 0.08, 0.05)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad
    left, top, right, bottom = 90, 100, 1030, 545

    def xy(x: float, y: float) -> tuple[float, float]:
        return (
            left + (x - x_min) / (x_max - x_min) * (right - left),
            bottom - (y - y_min) / (y_max - y_min) * (bottom - top),
        )

    image = Image.new("RGB", (1100, 650), "white")
    draw = ImageDraw.Draw(image)
    draw.text((left, 18), title, fill="#111827")
    draw.text((left, 41), subtitle, fill="#475569")
    draw.text((10, 78), y_label, fill="#111827")
    for i in range(5):
        value = y_min + (y_max - y_min) * i / 4
        y = xy(x_min, value)[1]
        draw.line((left, y, right, y), fill="#e2e8f0")
        draw.text((10, y - 6), f"{value:.3g}", fill="#475569")
        x_value = x_min + (x_max - x_min) * i / 4
        x = xy(x_value, y_min)[0]
        draw.text((x - 10, bottom + 12), f"{x_value:.3g}", fill="#475569")
    if phase_boundary is not None and x_min <= phase_boundary <= x_max:
        x = xy(phase_boundary, y_min)[0]
        draw.line((x, top, x, bottom), fill="#7c3aed", width=2)
        draw.text((x + 4, top + 5), "joint F3 begins", fill="#7c3aed")
    if zero_line:
        y = xy(x_min, 0)[1]
        draw.line((left, y, right, y), fill="#334155", width=2)
    draw.rectangle((left, top, right, bottom), outline="#334155")
    for index, (label, color, values) in enumerate(series):
        coords = [xy(x, y) for x, y in values]
        if connect_points and len(coords) > 1:
            draw.line(coords, fill=color, width=2)
        for x, y in coords:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        x = left + index * 270
        draw.line((x, 600, x + 20, 600), fill=color, width=3)
        draw.text((x + 26, 594), label, fill="#111827")
    draw.text(((left + right) / 2 - 30, 570), x_label, fill="#111827")
    image.save(path)


def render_training(rows: list[dict], path: Path) -> None:
    train, validation = [], []
    boundary = None
    previous_phase = None
    for row in rows:
        epoch = _number(row["epoch"], "epoch")
        train.append((epoch, _number(row["train_loss"], "train_loss")))
        if row.get("validation_loss") is not None:
            validation.append((epoch, _number(row["validation_loss"], "validation_loss")))
        phase = row.get("training_phase")
        if previous_phase == "adapter" and phase == "joint" and boundary is None:
            boundary = epoch
        previous_phase = phase
    series = [("training objective", "#2563eb", train)]
    if validation:
        series.append(("validation answer loss", "#dc2626", validation))
    _chart(
        "Training and validation losses",
        "Training may include auxiliary losses; validation is answer loss only.",
        "epoch", "loss", series, path, phase_boundary=boundary,
    )


def render_grounding(rows: list[dict], path: Path) -> None:
    swapped, zero = [], []
    for i, row in enumerate(rows, start=1):
        matched = _number(row["matched_loss"], "matched_loss")
        swapped.append((i, _number(row["swapped_loss"], "swapped_loss") - matched))
        zero.append((i, _number(row["zero_loss"], "zero_loss") - matched))
    better = sum(value > 0 for _, value in swapped)
    _chart(
        "Grounding sensitivity: answer loss differences",
        f"Above zero favors matched events; {better}/{len(rows)} matched < swapped. Not proof of grounding.",
        "validation example", "loss difference",
        [("swapped minus matched", "#2563eb", swapped),
         ("zero minus matched", "#dc2626", zero)],
        path, zero_line=True, connect_points=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training and grounding diagnostics.")
    parser.add_argument("--metrics", type=Path, required=True, help="Training train_metrics.jsonl")
    parser.add_argument("--grounding-predictions", type=Path, help="validate_grounding predictions.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    training = _read_rows(args.metrics)
    grounding = _read_rows(args.grounding_predictions) if args.grounding_predictions else None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    render_training(training, args.output_dir / "training.png")
    if grounding is not None:
        render_grounding(grounding, args.output_dir / "grounding.png")
    print(f"Saved plots to {args.output_dir}")


if __name__ == "__main__":
    main()
