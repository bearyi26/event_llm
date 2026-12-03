from __future__ import annotations

import csv
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np


CATEGORIES = (
    "object_recognition",
    "action_interpretation",
    "scene_relationships",
)

DEFAULT_F3_SENSOR_SIZE = (640, 480)


@dataclass(frozen=True)
class Example:
    id: str
    event_data: str
    question: str
    answer: str
    category: str | None = None


@dataclass(frozen=True)
class EventWindow:
    points: np.ndarray
    has_events: bool


def event_class_id(event_data: str) -> str:
    parts = PurePosixPath(event_data).parts
    if parts and parts[0] == "event_npy":
        parts = parts[1:]
    if len(parts) != 2 or not re.fullmatch(r"n\d{8}", parts[0]):
        return ""
    if not parts[1].startswith(parts[0] + "_"):
        return ""
    return parts[0]


def load_imagenet_synsets(path: Path) -> list[str]:
    synsets = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(synsets) != 1000 or len(set(synsets)) != 1000:
        raise ValueError(f"Expected exactly 1000 unique ImageNet synsets in {path}")
    if any(not re.fullmatch(r"n\d{8}", synset) for synset in synsets):
        raise ValueError(f"Invalid ImageNet synset in {path}")
    return synsets


def load_imagenet_synset_names(path: Path, synsets: list[str]) -> dict[str, str]:
    names: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0] in names:
            raise ValueError(f"Invalid or duplicate synset name at line {line_number} of {path}")
        names[parts[0]] = parts[1]
    missing = set(synsets) - names.keys()
    if missing:
        raise ValueError(f"ImageNet name mapping is missing {len(missing)} synsets")
    return {synset: names[synset] for synset in synsets}


def _clean_question(value: str) -> str:
    return value.replace("<event>", "", 1).strip()


def load_eventgpt_examples(annotation_file: Path) -> list[Example]:
    records = json.loads(annotation_file.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {annotation_file}")

    examples: list[Example] = []
    for index, record in enumerate(records):
        try:
            record_id = str(record["id"])
            event_data = str(record["event_data"])
            conversations = record["conversations"]
            if len(conversations) != 2:
                raise ValueError("expected exactly one human question and one GPT answer")
            if conversations[0]["from"] != "human" or conversations[1]["from"] != "gpt":
                raise ValueError("expected conversation roles ['human', 'gpt']")
            question = _clean_question(str(conversations[0]["value"]))
            answer = str(conversations[1]["value"]).strip()
            if not record_id or not event_data or not question or not answer:
                raise ValueError("id, event path, question, and answer must be non-empty")
            _validate_relative_event_path(event_data)
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"Invalid EventGPT record at index {index}: {exc}") from exc
        examples.append(Example(record_id, event_data, question, answer))
    return examples


def _validate_relative_event_path(event_data: str) -> PurePosixPath:
    relative = PurePosixPath(event_data)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"event_data must be a safe relative path: {event_data!r}")
    parts = relative.parts[1:] if relative.parts[:1] == ("event_npy",) else relative.parts
    if not parts or any(part in ("", ".") for part in parts):
        raise ValueError(f"invalid event_data path: {event_data!r}")
    return PurePosixPath(*parts)


def resolve_event_path(data_root: Path, event_data: str) -> Path:
    relative = _validate_relative_event_path(event_data)
    event_root = (data_root / "event_npy").resolve()
    path = (event_root / Path(*relative.parts)).resolve()
    if path != event_root and event_root not in path.parents:
        raise ValueError(f"event_data resolves outside the event_npy directory: {event_data!r}")
    return path


def load_event_stream(event_file: Path) -> dict[str, np.ndarray]:
    # EventGPT stores its event dictionaries as NumPy object arrays.
    loaded = np.load(event_file, allow_pickle=True)
    if loaded.shape != () or loaded.dtype != object:
        raise ValueError(f"Expected an EventGPT scalar object array in {event_file}")
    event_data = loaded.item()
    if not isinstance(event_data, dict):
        raise ValueError(f"Expected an event dictionary in {event_file}")

    required = ("x", "y", "t", "p")
    missing = [key for key in required if key not in event_data]
    if missing:
        raise ValueError(f"{event_file} is missing event fields: {', '.join(missing)}")

    arrays = {key: np.asarray(event_data[key]).reshape(-1) for key in required}
    lengths = {array.size for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"Event arrays in {event_file} have different lengths")
    if not arrays["t"].size:
        raise ValueError(f"No events found in {event_file}")
    if any(not np.issubdtype(array.dtype, np.number) for array in arrays.values()):
        raise ValueError(f"Event arrays in {event_file} must be numeric")
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError(f"Event arrays in {event_file} contain non-finite values")

    if np.any(np.diff(arrays["t"].astype(np.int64)) < 0):
        order = np.argsort(arrays["t"], kind="stable")
        arrays = {key: array[order] for key, array in arrays.items()}
    if np.any(arrays["x"] < 0) or np.any(arrays["y"] < 0):
        raise ValueError(f"Event coordinates in {event_file} must be non-negative")
    if not np.isin(arrays["p"], (0, 1)).all():
        raise ValueError(f"Event polarities in {event_file} must be encoded as 0 or 1")
    return arrays


def event_sensor_size(
    events: dict[str, np.ndarray], sensor_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    if sensor_size is None:
        width = int(events["x"].max()) + 1
        height = int(events["y"].max()) + 1
    else:
        width, height = sensor_size
        if (np.any(events["x"] < 0) or np.any(events["x"] >= width)
                or np.any(events["y"] < 0) or np.any(events["y"] >= height)):
            raise ValueError(f"Event coordinates outside {width}x{height} sensor")
    if width <= 0 or height <= 0:
        raise ValueError("Event stream has invalid spatial dimensions")
    return width, height


def make_event_windows(
    event_data: dict[str, np.ndarray],
    window_ms: int = 20,
    max_windows: int = 5,
    f3_reverse_time: bool = False,
    sensor_size: tuple[int, int] | None = None,
) -> list[EventWindow]:
    if window_ms <= 0 or max_windows <= 0:
        raise ValueError("window_ms and max_windows must be positive")

    times = event_data["t"].astype(np.float64)
    first_time = float(times.min())
    span_us = float(times.max() - first_time + 1)
    window_us = window_ms * 1000
    num_windows = max(1, math.ceil(span_us / window_us))
    if num_windows > max_windows:
        raise ValueError(
            f"Event stream spans {span_us / 1000:.1f} ms, exceeding the "
            f"{max_windows * window_ms} ms configured maximum"
        )

    width, height = event_sensor_size(event_data, sensor_size)

    windows: list[EventWindow] = []
    for index in range(max_windows):
        start = first_time + index * window_us
        selected = (times >= start) & (times < start + window_us)
        if not selected.any():
            windows.append(EventWindow(np.empty((0, 4), dtype=np.float32), False))
            continue

        window_times = times[selected]
        if f3_reverse_time:
            normalized_time = np.floor((start + window_us - window_times) / 1000) / window_ms
        else:
            normalized_time = (window_times - start).astype(np.float32) / window_us
        points = np.column_stack(
            (
                event_data["x"][selected].astype(np.float32) / width,
                event_data["y"][selected].astype(np.float32) / height,
                normalized_time.astype(np.float32),
                event_data["p"][selected].astype(np.float32),
            )
        )
        if not np.isfinite(points).all() or np.any(points[:, :3] < 0) or np.any(points[:, :3] > 1):
            raise ValueError("Normalized event coordinates must be finite and in [0, 1]")
        windows.append(EventWindow(points, True))
    return windows


def f3_sensor_geometry(
    events: dict[str, np.ndarray], width: int, height: int,
    sensor_size: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    sensor_w, sensor_h = event_sensor_size(events, sensor_size)
    if sensor_w > width or sensor_h > height:
        raise ValueError("Sensor dimensions exceed the F3 field; resizing is not implicit")
    return sensor_w, sensor_h, (width - sensor_w) // 2, (height - sensor_h) // 2


def read_reviewed_examples(review_file: Path, expected_count: int = 100) -> list[Example]:
    examples: list[Example] = []
    for line_number, line in enumerate(review_file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            example = Example(
                id=str(row["id"]),
                event_data=str(row["event_data"]),
                question=str(row["question"]).strip(),
                answer=str(row["answer"]).strip(),
                category=str(row["category"]),
            )
            _validate_relative_event_path(example.event_data)
            if example.category not in CATEGORIES:
                raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
            if not all((example.id, example.question, example.answer)):
                raise ValueError("id, question, and answer must be non-empty")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid reviewed example at line {line_number}: {exc}") from exc
        examples.append(example)
    if len(examples) != expected_count:
        raise ValueError(f"Expected {expected_count} reviewed examples; found {len(examples)}")
    ids = [example.id for example in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("Reviewed test examples must have unique ids")
    if expected_count == 100 and {example.category for example in examples} != set(CATEGORIES):
        raise ValueError("The 100-example test set must include all three categories")
    return examples


def export_review_candidates(
    examples: Iterable[Example],
    data_root: Path,
    output_file: Path,
    count: int = 100,
    seed: int = 42,
) -> int:
    if count <= 0:
        raise ValueError("count must be positive")
    candidates: dict[str, Example] = {}
    for example in examples:
        event_path = resolve_event_path(data_root, example.event_data)
        if event_path.is_file():
            candidates.setdefault(example.event_data, example)

    available = list(candidates.values())
    if len(available) < count:
        raise ValueError(
            f"Only {len(available)} distinct event files are available; "
            f"{count} are required. Finish downloading the dataset and retry."
        )
    random.Random(seed).shuffle(available)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fields = ("id", "event_data", "question", "reference", "category", "keep", "review_notes")
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for example in available[:count]:
            writer.writerow(
                {
                    "id": example.id,
                    "event_data": example.event_data,
                    "question": example.question,
                    "reference": example.answer,
                    "category": "",
                    "keep": "",
                    "review_notes": "",
                }
            )
    return count


def import_reviewed_csv(
    review_csv: Path,
    annotations: list[Example],
    data_root: Path,
    output_file: Path,
    expected_count: int = 100,
) -> int:
    by_id = {example.id: example for example in annotations}
    reviewed: list[dict[str, Any]] = []
    with review_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "category", "keep"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Review CSV must include columns: {', '.join(sorted(required))}")
        seen: set[str] = set()
        for row_number, row in enumerate(reader, 2):
            record_id = (row.get("id") or "").strip()
            if not record_id:
                raise ValueError(f"Missing id in review CSV row {row_number}")
            if record_id in seen:
                raise ValueError(f"Duplicate id {record_id!r} in review CSV")
            seen.add(record_id)
            keep = (row.get("keep") or "").strip().lower()
            if keep not in {"yes", "no", "true", "false", "1", "0"}:
                raise ValueError(f"keep must be yes/no in review CSV row {row_number}")
            if keep in {"no", "false", "0"}:
                continue
            if record_id not in by_id:
                raise ValueError(f"Unknown EventGPT id {record_id!r} in review CSV")
            source = by_id[record_id]
            category = (row.get("category") or "").strip()
            if category not in CATEGORIES:
                raise ValueError(
                    f"Invalid or missing category in row {row_number}; "
                    f"choose one of {', '.join(CATEGORIES)}"
                )
            event_path = resolve_event_path(data_root, source.event_data)
            if not event_path.is_file():
                raise FileNotFoundError(f"Reviewed event file is missing: {event_path}")
            reviewed.append(
                {
                    **asdict(source),
                    "category": category,
                    "review_notes": (row.get("review_notes") or "").strip(),
                    "reviewed": True,
                }
            )
    if len(reviewed) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} accepted examples; found {len(reviewed)}"
        )
    if expected_count == 100 and {row["category"] for row in reviewed} != set(CATEGORIES):
        raise ValueError("The 100-example test set must include all three categories")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as handle:
        for row in reviewed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(reviewed)


def select_train_validation_examples(
    examples: list[Example],
    test_examples: list[Example],
    data_root: Path,
    train_count: int,
    validation_count: int,
    validation_fraction: float = 0.05,
    seed: int = 42,
    validation_data_root: Path | None = None,
) -> tuple[list[Example], list[Example], int]:
    if train_count <= 0 or validation_count < 0:
        raise ValueError("train_count must be positive and validation_count cannot be negative")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    if validation_data_root is not None:
        _, validation, _ = select_train_validation_examples(
            examples, test_examples, validation_data_root, 1, validation_count,
            validation_fraction, seed,
        )
        excluded_ids = {example.id for example in (*test_examples, *validation)}
        excluded_events = {
            _validate_relative_event_path(example.event_data) for example in (*test_examples, *validation)
        }
        existence: dict[str, bool] = {}
        candidates = []
        missing_count = 0
        for example in examples:
            if (example.id in excluded_ids
                    or _validate_relative_event_path(example.event_data) in excluded_events):
                continue
            if example.event_data not in existence:
                existence[example.event_data] = resolve_event_path(data_root, example.event_data).is_file()
            if existence[example.event_data]:
                candidates.append(example)
            else:
                missing_count += 1
        if len(candidates) < train_count:
            raise ValueError(
                f"Requested {train_count} training examples, but only {len(candidates)} "
                "are available after excluding the fixed test and validation events"
            )
        random.Random(seed).shuffle(candidates)
        return candidates[:train_count], validation, missing_count

    test_ids = {example.id for example in test_examples}
    test_events = {_validate_relative_event_path(example.event_data) for example in test_examples}
    existence: dict[PurePosixPath, bool] = {}
    candidates: list[Example] = []
    missing_count = 0
    for example in examples:
        event_path = _validate_relative_event_path(example.event_data)
        if example.id in test_ids or event_path in test_events:
            continue
        if event_path not in existence:
            existence[event_path] = resolve_event_path(
                data_root,
                example.event_data,
            ).is_file()
        is_available = existence[event_path]
        if is_available:
            candidates.append(example)
        else:
            missing_count += 1

    by_event: dict[PurePosixPath, list[Example]] = {}
    for example in candidates:
        by_event.setdefault(_validate_relative_event_path(example.event_data), []).append(example)
    event_paths = list(by_event)
    random.Random(seed).shuffle(event_paths)
    if len(event_paths) < 2 and validation_count:
        raise ValueError("At least two available event files are required for train/validation splits")

    validation_event_count = (
        max(1, round(len(event_paths) * validation_fraction))
        if validation_count
        else 0
    )
    validation_events = set(event_paths[:validation_event_count])
    train_pool = [
        example for example in candidates
        if _validate_relative_event_path(example.event_data) not in validation_events
    ]
    validation_pool = [
        example for example in candidates
        if _validate_relative_event_path(example.event_data) in validation_events
    ]

    if len(train_pool) < train_count:
        raise ValueError(
            f"Requested {train_count} training examples, but only {len(train_pool)} "
            f"are available after excluding the fixed test set and validation events"
        )
    if len(validation_pool) < validation_count:
        raise ValueError(
            f"Requested {validation_count} validation examples, but only "
            f"{len(validation_pool)} are available from the held-out event files"
        )
    random.Random(seed).shuffle(train_pool)
    random.Random(seed + 1).shuffle(validation_pool)
    return train_pool[:train_count], validation_pool[:validation_count], missing_count

