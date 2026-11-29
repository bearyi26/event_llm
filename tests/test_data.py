import csv
import json
from pathlib import Path

import numpy as np
import pytest

from event_llm.data import (
    Example,
    export_review_candidates,
    import_reviewed_csv,
    load_event_stream,
    load_eventgpt_examples,
    make_event_windows,
    resolve_event_path,
    select_train_validation_examples,
)


def _write_event_file(path: Path, offset: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        path,
        {
            "x": np.array([0, 9, 4], dtype=np.uint16),
            "y": np.array([0, 7, 3], dtype=np.uint16),
            "t": np.array([offset, offset + 19_999, offset + 20_000], dtype=np.uint32),
            "p": np.array([0, 1, 0], dtype=np.uint8),
        },
    )


def _write_annotations(path: Path, count: int = 3) -> list[Example]:
    records = []
    for index in range(count):
        event_data = f"sequence/stream_{index}.npy"
        records.append(
            {
                "id": f"id-{index}",
                "event_data": event_data,
                "conversations": [
                    {"from": "human", "value": f"<event>\nQuestion {index}?"},
                    {"from": "gpt", "value": f"Answer {index}."},
                ],
            }
        )
    path.write_text(json.dumps(records), encoding="utf-8")
    return load_eventgpt_examples(path)


def test_loads_eventgpt_records_and_normalizes_event_windows(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    event_file = data_root / "event_npy/sequence/stream_0.npy"
    _write_event_file(event_file)
    annotation_file = tmp_path / "annotations.json"
    examples = _write_annotations(annotation_file)

    assert examples[0].question == "Question 0?"
    arrays = load_event_stream(event_file)
    windows = make_event_windows(arrays, window_ms=20, max_windows=5)

    assert [window.has_events for window in windows] == [True, True, False, False, False]
    assert windows[0].points.shape == (2, 4)
    assert windows[0].points[1, 0] == pytest.approx(0.9)
    assert windows[0].points[1, 2] == pytest.approx(19_999 / 20_000)
    assert windows[1].points[0, 2] == pytest.approx(0)
    assert windows[1].points[0, 3] == 0


def test_event_paths_cannot_escape_dataset_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="safe relative path"):
        resolve_event_path(tmp_path, "../outside.npy")


def test_review_csv_round_trip_requires_categorized_accepted_rows(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    annotation_file = tmp_path / "annotations.json"
    examples = _write_annotations(annotation_file)
    for index in range(len(examples)):
        _write_event_file(data_root / "event_npy" / examples[index].event_data, index * 30_000)

    review_csv = tmp_path / "review.csv"
    assert export_review_candidates(examples, data_root, review_csv, count=2, seed=1) == 2
    with review_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0])

    for row in rows:
        row["keep"] = "yes"
        row["category"] = "object_recognition"
    with review_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    output = tmp_path / "test.jsonl"
    assert import_reviewed_csv(
        review_csv,
        examples,
        data_root,
        output,
        expected_count=2,
    ) == 2
    imported = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(imported) == 2
    assert all(record["reviewed"] for record in imported)
    assert all(record["category"] == "object_recognition" for record in imported)


def test_train_validation_split_does_not_overlap_test_event(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    annotation_file = tmp_path / "annotations.json"
    examples = _write_annotations(annotation_file, count=5)
    for index, example in enumerate(examples):
        _write_event_file(data_root / "event_npy" / example.event_data, index * 20_000)

    train, validation, missing = select_train_validation_examples(
        examples,
        [examples[0]],
        data_root,
        train_count=2,
        validation_count=1,
        validation_fraction=0.25,
        seed=3,
    )

    assert missing == 0
    assert examples[0].event_data not in {row.event_data for row in train + validation}
    assert not ({row.event_data for row in train} & {row.event_data for row in validation})

