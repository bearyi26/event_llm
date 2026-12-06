"""Render accumulated frames for one event stream.

Usage: .venv/bin/python scripts/accumulate_events.py <event.npy> [--output-dir DIR] [--window-ms 20]

Writes:
  polarity_all.png          whole stream, CLIP-branch colors (last event per pixel; red=ON, blue=OFF)
  polarity_window_XX.png    the same rendering per window (what CLIP sees for each window)
  counts_all.png            unsigned log1p event counts for the whole stream (polarity ignored)
  counts_window_XX.png      the same count rendering per window
  counts.npy                int32 [height, width] unsigned event counts
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from event_llm.data import load_event_stream

SENSOR_WIDTH, SENSOR_HEIGHT = 640, 480


def polarity_frame(x: np.ndarray, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    image = np.full((SENSOR_HEIGHT, SENSOR_WIDTH, 3), 255, dtype=np.uint8)
    if len(x) == 0:
        return image
    indices = y * SENSOR_WIDTH + x
    _, reverse = np.unique(indices[::-1], return_index=True)
    last = len(indices) - 1 - reverse
    image[y[last], x[last]] = np.where(
        p[last, None] == 0, np.array([0, 0, 255], np.uint8), np.array([255, 0, 0], np.uint8),
    )
    return image


def count_frame(counts: np.ndarray) -> np.ndarray:
    scaled = np.log1p(counts.astype(np.float64))
    if scaled.max() > 0:
        scaled /= scaled.max()
    return (255 - scaled * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("event_file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--window-ms", type=float, default=20.0)
    args = parser.parse_args()

    events = load_event_stream(args.event_file)
    x, y = events["x"].astype(np.int64), events["y"].astype(np.int64)
    t, p = events["t"].astype(np.float64), events["p"]
    if len(t) == 0:
        raise SystemExit("Event stream is empty")
    if x.min() < 0 or y.min() < 0 or x.max() >= SENSOR_WIDTH or y.max() >= SENSOR_HEIGHT:
        raise SystemExit(f"Events fall outside the {SENSOR_WIDTH}x{SENSOR_HEIGHT} sensor")

    output = args.output_dir or Path("outputs/accumulated") / args.event_file.parent.name / args.event_file.stem
    output.mkdir(parents=True, exist_ok=True)

    Image.fromarray(polarity_frame(x, y, p)).save(output / "polarity_all.png")
    windows = ((t - t[0]) // (args.window_ms * 1000)).astype(np.int64)
    for window in range(int(windows.max()) + 1):
        selection = windows == window
        Image.fromarray(polarity_frame(x[selection], y[selection], p[selection])).save(
            output / f"polarity_window_{window:02d}.png"
        )
        window_counts = np.zeros((SENSOR_HEIGHT, SENSOR_WIDTH), dtype=np.int32)
        np.add.at(window_counts, (y[selection], x[selection]), 1)
        Image.fromarray(count_frame(window_counts)).save(output / f"counts_window_{window:02d}.png")
        print(f"window {window}: {int(selection.sum())} events")
    counts = np.zeros((SENSOR_HEIGHT, SENSOR_WIDTH), dtype=np.int32)
    np.add.at(counts, (y, x), 1)
    np.save(output / "counts.npy", counts)
    Image.fromarray(count_frame(counts)).save(output / "counts_all.png")

    duration_ms = (t[-1] - t[0]) / 1000
    print(f"{len(t)} events over {duration_ms:.2f} ms, {int(windows.max()) + 1} window(s), "
          f"{(p != 0).sum()} ON / {(p == 0).sum()} OFF, {np.count_nonzero(counts)} active pixels")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
