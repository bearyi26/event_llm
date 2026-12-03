import csv
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from event_llm.baselines import VoxelFeatureExtractor
from event_llm.evaluate import run_evaluation
from event_llm.data import (
    Example,
    export_review_candidates,
    import_reviewed_csv,
    load_imagenet_synsets,
    load_imagenet_synset_names,
    load_event_stream,
    load_eventgpt_examples,
    make_event_windows,
    read_reviewed_examples,
    resolve_event_path,
    select_train_validation_examples,
)


def test_imagenet_synset_mapping_uses_official_order_and_names(tmp_path):
    synsets = [f"n{index:08d}" for index in range(1000)]
    synset_path = tmp_path / "imagenet_synsets.txt"
    synset_path.write_text("\n".join(synsets) + "\n")
    names_path = tmp_path / "imagenet_synset_to_lemma.txt"
    names_path.write_text("\n".join(f"{synset}\tclass {index}" for index, synset in enumerate(synsets)))
    loaded = load_imagenet_synsets(synset_path)
    names = load_imagenet_synset_names(names_path, loaded)
    assert loaded == synsets
    assert names[synsets[207]] == "class 207"


@pytest.mark.parametrize("synsets", [["n00000001"] * 1000, ["invalid"] * 1000])
def test_imagenet_synset_mapping_rejects_bad_vocabulary(tmp_path, synsets):
    path = tmp_path / "imagenet_synsets.txt"
    path.write_text("\n".join(synsets))
    with pytest.raises(ValueError, match="ImageNet synsets"):
        load_imagenet_synsets(path)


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


def test_f3_reverse_time_bins_and_fixed_window_boundaries() -> None:
    times = np.array([100_000, 100_001, 100_999, 101_000, 119_000, 119_999, 120_000, 125_000])
    data = {
        "x": np.zeros(len(times)), "y": np.zeros(len(times)),
        "t": times, "p": np.zeros(len(times)),
    }
    windows = make_event_windows(data, window_ms=20, max_windows=3, f3_reverse_time=True)
    assert [window.has_events for window in windows] == [True, True, False]
    assert windows[0].points[:, 2] == pytest.approx([1, 0.95, 0.95, 0.95, 0.05, 0])
    assert windows[1].points[:, 2] == pytest.approx([1, 0.75])
    forward = make_event_windows(data, window_ms=20, max_windows=3)
    assert forward[0].points[:, 2] == pytest.approx(
        [0, 1 / 20_000, 999 / 20_000, 0.05, 0.95, 19_999 / 20_000]
    )


def test_three_windows_accept_60ms_and_reject_longer_streams() -> None:
    data = {
        "x": np.zeros(2), "y": np.zeros(2),
        "t": np.array([0, 59_999]), "p": np.zeros(2),
    }
    windows = make_event_windows(data, window_ms=20, max_windows=3)
    assert len(windows) == 3
    assert [window.has_events for window in windows] == [True, False, True]
    data["t"][-1] = 60_000
    with pytest.raises(ValueError, match="60 ms configured maximum"):
        make_event_windows(data, window_ms=20, max_windows=3)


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


def test_split_treats_prefixed_paths_as_the_same_event(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    examples = _write_annotations(tmp_path / "annotations.json", count=12)
    for example in examples:
        _write_event_file(data_root / "event_npy" / example.event_data)
    examples += [
        Example(f"alias-{index}", f"event_npy/{example.event_data}", "q", "a")
        for index, example in enumerate(examples)
    ]

    train, validation, _ = select_train_validation_examples(
        examples, [examples[0]], data_root, 12, 4,
        validation_fraction=0.25, seed=3,
    )
    normalize = lambda example: example.event_data.removeprefix("event_npy/")
    train_events = {normalize(example) for example in train}
    validation_events = {normalize(example) for example in validation}
    assert not train_events & validation_events
    assert normalize(examples[0]) not in train_events | validation_events


def test_training_sizes_use_nested_subsets_and_fixed_validation(tmp_path: Path) -> None:
    data_root = tmp_path / "datasets"
    examples = _write_annotations(tmp_path / "annotations.json", count=30)
    for example in examples:
        _write_event_file(data_root / "event_npy" / example.event_data)

    def split(count: int):
        return select_train_validation_examples(
            examples, [examples[0]], data_root, count, 3,
            validation_fraction=0.25, seed=3,
        )

    small_train, small_validation, _ = split(4)
    large_train, large_validation, _ = split(12)
    assert small_train == large_train[:4]
    assert small_validation == large_validation


def test_expanded_data_keeps_snapshot_validation_and_excludes_its_events(tmp_path: Path) -> None:
    snapshot, full = tmp_path / "snapshot", tmp_path / "full"
    examples = _write_annotations(tmp_path / "annotations.json", count=30)
    for example in examples:
        _write_event_file(full / "event_npy" / example.event_data)
    for example in examples[:15]:
        _write_event_file(snapshot / "event_npy" / example.event_data)
    test = [examples[0]]
    _, fixed_validation, _ = select_train_validation_examples(
        examples, test, snapshot, 4, 3, validation_fraction=0.25, seed=3,
    )
    alias = Example("alias", f"event_npy/{test[0].event_data}", "q", "a")
    expanded_examples = examples + [alias]
    small, validation, missing = select_train_validation_examples(
        expanded_examples, test, full, 8, 3, validation_fraction=0.25, seed=3,
        validation_data_root=snapshot,
    )
    large, validation_again, _ = select_train_validation_examples(
        expanded_examples, test, full, 20, 3, validation_fraction=0.25, seed=3,
        validation_data_root=snapshot,
    )
    assert validation == validation_again == fixed_validation
    assert small == large[:8]
    assert not {e.event_data for e in large} & {e.event_data for e in validation + test}
    assert alias not in large
    assert missing == 0
    assert any(e not in examples[:15] for e in large)


def test_voxelizes_event_time_and_polarity(tmp_path: Path) -> None:
    event_file = tmp_path / "events.npy"
    _write_event_file(event_file)
    extractor = VoxelFeatureExtractor(window_ms=20, max_windows=2, pool_size=2)
    voxels, mask = extractor.extract(event_file)
    assert mask.tolist() == [True, True]
    assert voxels.shape == (2, 64, 64, 10)
    assert voxels[0, 0, 0, 0].item() == pytest.approx(np.log(2))
    assert voxels[0, 56, 57, 9].item() == pytest.approx(np.log(2))
    assert voxels[1, 24, 25, 0].item() == pytest.approx(np.log(2))


def test_proposal_test_set_requires_all_categories(tmp_path: Path) -> None:
    path = tmp_path / "test.jsonl"
    rows = [
        {
            "id": str(i), "event_data": f"events/{i}.npy", "question": "q",
            "answer": "a", "category": "object_recognition",
        }
        for i in range(100)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="all three categories"):
        read_reviewed_examples(path)
    rows[0]["category"] = "action_interpretation"
    rows[1]["category"] = "scene_relationships"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert len(read_reviewed_examples(path)) == 100


def test_evaluation_rejects_a_different_test_file(tmp_path: Path) -> None:
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("different data")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter.pt").touch()
    (checkpoint / "config.json").write_text(json.dumps({"test_sha256": "incorrect"}))
    with pytest.raises(ValueError, match="differs from the fixed test set"):
        run_evaluation(Namespace(test_jsonl=str(test_file), checkpoint=str(checkpoint)))

