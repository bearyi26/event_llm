import json
from pathlib import Path

import torch

from event_llm import train
from event_llm.cli import _build_parser
from event_llm.data import Example


class Cache:
    def __init__(self, *args, **kwargs):
        pass

    def get(self, example):
        return torch.tensor([float(example.id) + 1]), torch.tensor([True])


class LanguageModel:
    hidden_size = 1

    def __init__(self, *args, **kwargs):
        pass

    def loss(self, adapter, features, mask, question, answer):
        return adapter(features).square().mean()

    def batch_loss(self, adapter, features, mask, questions, answers):
        return adapter(features).square().mean()


def _configure_fakes(set_attribute) -> None:
    examples = [Example(str(i), f"{i}.npy", "question", "answer") for i in range(8)]
    set_attribute(train, "load_eventgpt_examples", lambda path: examples)
    set_attribute(train, "read_reviewed_examples", lambda *args, **kwargs: [])
    set_attribute(
        train, "select_train_validation_examples",
        lambda *args, **kwargs: (examples[:5], examples[5:], 0),
    )
    set_attribute(train, "build_extractor", lambda *args: object())
    set_attribute(train, "FeatureCache", Cache)
    set_attribute(train, "NemotronLanguageModel", LanguageModel)
    set_attribute(train, "build_adapter", lambda config: torch.nn.Linear(1, 1))


def _args(tmp_path: Path, output: str):
    return _build_parser().parse_args([
        "train", "--annotations", str(tmp_path / "annotations.json"),
        "--test-jsonl", str(tmp_path / "test.jsonl"),
        "--output-dir", str(tmp_path / output), "--device", "cpu",
        "--gradient-accumulation-steps", "4", "--micro-batch-size", "2", "--log-every", "1",
    ])


def _distributed_worker(rank: int, root: str) -> None:
    torch.set_num_threads(1)
    root_path = Path(root)
    torch.distributed.init_process_group(
        "gloo", init_method=(root_path / "rendezvous").as_uri(), rank=rank, world_size=2,
    )
    try:
        _configure_fakes(setattr)
        train._run_training(_args(root_path, "distributed"), torch.device("cpu"), rank, 2)
    finally:
        torch.distributed.destroy_process_group()


def test_training_logs_batched_and_uneven_progress(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    args = _args(tmp_path, "run")

    train.run_training(args)

    output = tmp_path / "run"
    records = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert [(row["phase"], row["completed_examples"]) for row in records] == [
        ("train", 4), ("train", 5), ("validation", 2), ("validation", 3),
    ]
    assert all(row["mean_loss"] >= 0 for row in records)
    assert json.loads((output / "config.json").read_text())["micro_batch_size"] == 2
    assert len((output / "train_metrics.jsonl").read_text().splitlines()) == 1
    assert (output / "adapter.pt").is_file()

    torch.multiprocessing.start_processes(
        _distributed_worker, args=(str(tmp_path),), nprocs=2, start_method="spawn",
    )
    distributed = tmp_path / "distributed"
    records = [json.loads(line) for line in (distributed / "progress.jsonl").read_text().splitlines()]
    assert [(row["phase"], row["completed_examples"]) for row in records] == [
        ("train", 4), ("train", 5), ("validation", 3),
    ]
    single_state = torch.load(output / "adapter.pt", weights_only=True)
    distributed_state = torch.load(distributed / "adapter.pt", weights_only=True)
    for key in single_state:
        assert torch.allclose(single_state[key], distributed_state[key], atol=1e-6)
