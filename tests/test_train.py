import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import numpy as np
import torch

from event_llm import train
from event_llm.cli import _build_parser
from event_llm.data import Example, event_class_id


class Cache:
    def __init__(self, *args, **kwargs):
        self.pending = None

    @contextmanager
    def prefetch(self, examples, workers):
        self.pending = list(examples)
        try:
            yield
            assert not self.pending
        finally:
            self.pending = None

    def get(self, example):
        if self.pending is not None:
            assert self.pending.pop(0) == example
        return torch.tensor([float(example.id) + 1]), torch.tensor([True])


class LanguageModel:
    hidden_size = 1

    def __init__(self, *args, **kwargs):
        pass

    def loss(self, adapter, features, mask, question, answer):
        return adapter(features).square().mean()

    def batch_loss(self, adapter, features, mask, questions, answers):
        return adapter(features).square().mean()


class JointTestAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, features, mask):
        return self.linear(features), mask


class JointTestLanguageModel:
    hidden_size = 1
    device = torch.device("cpu")

    def __init__(self, *args, **kwargs):
        pass

    def batch_loss(self, adapter, features, masks, questions, answers, event_encoding):
        return event_encoding[0].square().mean()

    def batch_diffusion_loss(self, adapter, features, masks, questions, answers,
                             event_encoding, eps, block_size):
        assert block_size == 32
        return 2 * event_encoding[0].square().mean()


class GlobalTestLanguageModel(JointTestLanguageModel):
    def _answer_ids(self, answer):
        return torch.zeros(1, int(answer), dtype=torch.long)

    def batch_diffusion_loss_stats(self, adapter, features, masks, questions, answers,
                                   event_encoding=None, eps=1e-3, block_size=None):
        if event_encoding is None:
            event_encoding = adapter(features, masks)
        counts = torch.tensor([int(answer) for answer in answers])
        return 2 * event_encoding[0].reshape(-1) * counts, counts


def _configure_global_fakes(set_attribute):
    _configure_fakes(set_attribute)
    examples = [
        Example(str(i), f"{i}.npy", "question", str(length))
        for i, length in enumerate([32, 4, 10, 5, 7, 8, 2, 1])
    ]
    set_attribute(train, "load_eventgpt_examples", lambda path: examples)
    set_attribute(train, "select_train_validation_examples", lambda *args, **kwargs: (examples[:5], examples[5:], 0))
    set_attribute(train, "build_adapter", lambda config: JointTestAdapter())
    set_attribute(train, "NemotronLanguageModel", GlobalTestLanguageModel)


@pytest.mark.parametrize("micro_batch_size", [1, 2])
def test_global_diffusion_loss_uses_full_optimizer_batch_token_denominator(micro_batch_size):
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, features, mask):
            return features * self.scale, mask

    examples = [Example("0", "0.npy", "q", "32"), Example("1", "1.npy", "q", "4")]
    adapter, lm = Adapter(), GlobalTestLanguageModel()
    sums, counts = 0.0, 0.0
    for start in range(0, len(examples), micro_batch_size):
        batch = examples[start:start + micro_batch_size]
        components = {}
        loss = train._batch_loss(
            batch, Cache(), lm, adapter, "diffusion", global_diffusion=True,
            diffusion_group_tokens=36, diffusion_group_examples=2, components=components,
        )
        (loss * len(batch) / 2).backward()
        sums += components["diffusion_sum"].item()
        counts += components["diffusion_count"].item()
    assert sums / counts == pytest.approx(80 / 36)
    assert adapter.scale.grad.item() == pytest.approx(80 / 36)


def test_batch_loss_requests_features_together_when_supported():
    class BatchedCache(Cache):
        def get_many(self, examples):
            self.received = examples
            return [self.get(example) for example in examples]

    cache = BatchedCache()
    examples = [Example(str(i), f"{i}.npy", "question", "answer") for i in range(2)]
    loss = train._batch_loss(examples, cache, LanguageModel(), torch.nn.Linear(1, 1), "autoregressive")
    assert cache.received == examples
    assert torch.isfinite(loss)


def test_batched_diffusion_loss_uses_one_language_model_batch():
    class DiffusionCache(Cache):
        pass

    class DiffusionLanguageModel(LanguageModel):
        def __init__(self):
            self.calls = 0
            self.device = torch.device("cpu")

        def batch_diffusion_loss(self, adapter, features, mask, questions, answers, eps=1e-3):
            self.calls += 1
            assert features.shape[0] == len(questions) == len(answers) == 2
            return features.square().mean()

    examples = [Example(str(i), f"{i}.npy", "question", "answer") for i in range(2)]
    cache = DiffusionCache()
    lm = DiffusionLanguageModel()
    loss = train._batch_loss(examples, cache, lm, torch.nn.Linear(1, 1), "diffusion")
    assert lm.calls == 1
    assert torch.isfinite(loss)


def test_joint_loss_shares_encoding_and_combines_gradients():
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))
            self.calls = 0

        def forward(self, features, mask):
            self.calls += 1
            return features * self.scale, mask

    class Model:
        device = torch.device("cpu")

        def batch_loss(self, adapter, features, masks, questions, answers, event_encoding):
            self.encoding = event_encoding
            return event_encoding[0].mean()

        def batch_diffusion_loss(self, adapter, features, masks, questions, answers,
                                 event_encoding, eps, block_size):
            assert event_encoding is self.encoding
            assert (eps, block_size) == (0.02, 32)
            return event_encoding[0].square().mean()

    adapter, model = Adapter(), Model()
    examples = [Example(str(i), f"{i}.npy", "q", "a") for i in range(2)]
    components = {}
    loss = train._batch_loss(
        examples, Cache(), model, adapter, "joint",
        diffusion_eps=0.02, diffusion_training_block_size=32,
        joint_diffusion_weight=0.3, components=components,
    )
    assert adapter.calls == 1
    assert components["ar"].item() == pytest.approx(3.0)
    assert components["diffusion"].item() == pytest.approx(10.0)
    assert loss.item() == pytest.approx(6.0)
    loss.backward()
    assert adapter.scale.grad.item() == pytest.approx(4.5)


def test_joint_training_warmup_and_metrics(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)

    monkeypatch.setattr(train, "build_adapter", lambda config: JointTestAdapter())
    monkeypatch.setattr(train, "NemotronLanguageModel", JointTestLanguageModel)
    args = _args(tmp_path, "joint")
    args.mode, args.epochs, args.joint_ar_warmup_epochs = "joint", 2, 1
    args.save_every_epoch = True
    train.run_training(args)

    output = tmp_path / "joint"
    records = [json.loads(line) for line in (output / "train_metrics.jsonl").read_text().splitlines()]
    assert records[0]["joint_ar_warmup"] and records[0]["train_diffusion_loss"] is None
    assert not records[1]["joint_ar_warmup"]
    for row in records:
        assert row["validation_diffusion_loss"] == pytest.approx(2 * row["validation_ar_loss"])
        assert row["validation_loss"] == pytest.approx(1.6 * row["validation_ar_loss"])
    assert records[1]["train_diffusion_loss"] == pytest.approx(2 * records[1]["train_ar_loss"])
    config = json.loads((output / "config.json").read_text())
    assert config["mode"] == "joint" and config["diffusion_training_block_size"] == 32
    assert config["joint_diffusion_weight"] == 0.3 and not config["joint_ar_warmup"]
    warmup = json.loads((output / "checkpoints" / "epoch_001" / "config.json").read_text())
    assert warmup["joint_ar_warmup"]


def test_diffusion_validation_receives_configured_eps(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    calls = []

    def batch_diffusion_loss(self, adapter, features, mask, questions, answers, eps):
        calls.append((adapter.training, eps))
        return self.batch_loss(adapter, features, mask, questions, answers)

    monkeypatch.setattr(LanguageModel, "batch_diffusion_loss", batch_diffusion_loss, raising=False)
    args = _args(tmp_path, "diffusion")
    args.mode, args.epochs, args.diffusion_eps = "diffusion", 1, 0.02
    train.run_training(args)
    assert any(training for training, _ in calls)
    assert any(not training for training, _ in calls)
    assert all(eps == 0.02 for _, eps in calls)


def test_block_diffusion_training_and_validation_use_checkpoint_objective(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    calls = []

    def batch_diffusion_loss(self, adapter, features, mask, questions, answers, eps, block_size):
        calls.append((adapter.training, block_size))
        return self.batch_loss(adapter, features, mask, questions, answers)

    monkeypatch.setattr(LanguageModel, "batch_diffusion_loss", batch_diffusion_loss, raising=False)
    args = _args(tmp_path, "block_diffusion")
    args.mode, args.epochs, args.diffusion_training_block_size = "diffusion", 1, 8
    train.run_training(args)
    assert {training for training, _ in calls} == {True, False}
    assert all(size == 8 for _, size in calls)
    config = json.loads((tmp_path / "block_diffusion" / "config.json").read_text())
    assert config["diffusion_training_block_size"] == 8
    assert config["diffusion_loss_normalization"] == "eligible_block_tokens"


def test_cosine_schedule_updates_per_optimizer_step_and_logs_actual_rate(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    rates = []
    original_step = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        rates.append(optimizer.param_groups[0]["lr"])
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    args = _args(tmp_path, "cosine")
    args.epochs, args.lr_schedule = 2, "cosine"
    args.learning_rate, args.warmup_ratio, args.min_lr_ratio = 0.01, 0.5, 0.1
    train.run_training(args)

    assert rates == pytest.approx([0.005, 0.01, 0.0055, 0.001])
    output = tmp_path / "cosine"
    progress = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    training = [row for row in progress if row["phase"] == "train"]
    assert [row["learning_rate"] for row in training] == pytest.approx(rates)
    metrics = [json.loads(line) for line in (output / "train_metrics.jsonl").read_text().splitlines()]
    assert [row["learning_rate"] for row in metrics] == pytest.approx([0.01, 0.001])
    config = json.loads((output / "config.json").read_text())
    assert config["lr_schedule"] == "cosine"
    assert config["total_optimizer_updates"] == 4 and config["warmup_optimizer_updates"] == 2


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("warmup_ratio", -0.1, "warmup ratio"), ("warmup_ratio", 1, "warmup ratio"),
     ("min_lr_ratio", 1.1, "minimum learning rate ratio"), ("min_lr_ratio", float("nan"), "minimum learning rate ratio")],
)
def test_invalid_schedule_settings_are_rejected(tmp_path, field, value, message):
    args = _args(tmp_path, "invalid")
    setattr(args, field, value)
    with pytest.raises(ValueError, match=message):
        train.run_training(args)


def test_cosine_schedule_handles_short_and_no_warmup():
    assert train._cosine_lr_factor(0, 1, 0, 0.1) == pytest.approx(0.1)
    assert train._cosine_lr_factor(0, 2, 1, 0.1) == pytest.approx(1.0)
    assert train._cosine_lr_factor(1, 2, 1, 0.1) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="Invalid optimizer"):
        train._cosine_lr_factor(2, 2, 1, 0.1)


def test_clip_precompute_covers_unique_train_and_validation_cache_keys(tmp_path, monkeypatch):
    class ClipCache:
        def __init__(self):
            self.data_root = tmp_path
            self.batches = []

        def _cache_path(self, example, event_file):
            return tmp_path / "cache" / example.event_data.replace("/", "_")

        @contextmanager
        def prefetch(self, examples, workers):
            self.pending = list(examples)
            assert workers == 2
            yield
            assert not self.pending

        def get_many(self, examples):
            assert examples == self.pending[:len(examples)]
            del self.pending[:len(examples)]
            self.batches.append([example.event_data for example in examples])

    barriers = []
    monkeypatch.setattr(train.dist, "barrier", lambda: barriers.append(True))
    examples = [Example(str(i), f"{i}.npy", "q", "a") for i in range(5)]
    train_examples = [examples[0], examples[1], examples[0], examples[2]]
    validation = [examples[2], examples[3], examples[4]]
    caches = [ClipCache(), ClipCache()]
    for rank, cache in enumerate(caches):
        train._precompute_clip_cache(
            [(cache, train_examples), (cache, validation)], 2, 2, rank, 2,
        )
    assert caches[0].batches == [["0.npy", "2.npy"], ["3.npy"]]
    assert caches[1].batches == [["1.npy"], ["4.npy"]]
    assert len(barriers) == 4


def _clip_precompute_distributed_worker(rank: int, root: str) -> None:
    from event_llm.baselines import CLIPFeatureCache, CLIPFeatureExtractor

    torch.set_num_threads(1)
    root_path = Path(root)
    torch.distributed.init_process_group(
        "gloo", init_method=(root_path / "clip-rendezvous").as_uri(), rank=rank, world_size=2,
    )
    try:
        extractor = CLIPFeatureExtractor.__new__(CLIPFeatureExtractor)
        extractor.model_name, extractor.window_ms = "clip-test", 20
        extractor.max_windows, extractor.pool_size, extractor.cache_pool_size = 1, 8, 0
        extractor.prepare = lambda path: (torch.tensor([[int(path.stem)]]), torch.tensor([True]))
        batches = []

        def encode(items):
            batches.append(len(items))
            return [(pixels.float(), mask) for pixels, mask in items]

        extractor.extract_prepared_batch = encode
        cache = CLIPFeatureCache(extractor, root_path, root_path / "cache")
        examples = [Example(str(i), f"{i}.npy", "q", "a") for i in range(5)]
        train._precompute_clip_cache(
            [(cache, examples[:3] + examples[:1]), (cache, examples[3:])], 2, 1, rank, 2,
        )
        (root_path / f"clip-batches-{rank}.json").write_text(json.dumps(batches))
    finally:
        torch.distributed.destroy_process_group()


def test_clip_precompute_distributed_populates_shared_cache(tmp_path):
    (tmp_path / "event_npy").mkdir()
    for i in range(5):
        (tmp_path / "event_npy" / f"{i}.npy").touch()
    torch.multiprocessing.start_processes(
        _clip_precompute_distributed_worker, args=(str(tmp_path),), nprocs=2, start_method="spawn",
    )
    batches = [
        json.loads((tmp_path / f"clip-batches-{rank}.json").read_text())
        for rank in range(2)
    ]
    assert sum(map(sum, batches)) == 5
    files = list((tmp_path / "cache").glob("*.pt"))
    assert len(files) == 5
    values = sorted(torch.load(path, weights_only=True)["features"].item() for path in files)
    assert values == list(range(5))


@pytest.mark.parametrize(("backend", "disabled"), [("f3", False), ("f3-clip", True)])
def test_clip_precompute_rejects_incompatible_settings(tmp_path, backend, disabled):
    args = _args(tmp_path, "invalid")
    args.backend = backend
    args.precompute_clip_cache = True
    args.no_feature_cache = disabled
    with pytest.raises(ValueError, match="requires f3-clip or event-clip and feature caching"):
        train.run_training(args)


def test_fusion_precomputes_selected_files_before_loading_language_model(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    warmed = []

    class Extractor:
        def __init__(self):
            self.f3 = type("F3", (), {})()

    class ClipCache:
        def __init__(self, root):
            self.data_root = root

        def _cache_path(self, example, event_file):
            return tmp_path / "cache" / example.event_data

        @contextmanager
        def prefetch(self, examples, workers):
            self.pending = list(examples)
            yield
            assert not self.pending

        def get_many(self, examples):
            assert examples == self.pending[:len(examples)]
            del self.pending[:len(examples)]
            warmed.extend(example.event_data for example in examples)

    class FusionCache(Cache):
        def __init__(self, extractor, root, cache_dir, enabled):
            super().__init__()
            assert enabled
            self.clip_cache = ClipCache(root)

        def get(self, example):
            feature, mask = super().get(example)
            feature = feature.unsqueeze(0)
            return (feature, feature), (mask, mask)

        def get_many(self, examples):
            return [self.get(example) for example in examples]

    class LM:
        hidden_size = 1

        def __init__(self, *args, **kwargs):
            assert sorted(warmed) == [f"{i}.npy" for i in range(8)]

        def batch_loss(self, adapter, features, masks, questions, answers):
            return adapter(features[0]).square().mean()

        def loss(self, adapter, features, masks, question, answer):
            return adapter(features[0]).square().mean()

    monkeypatch.setattr(train, "F3CLIPFeatureExtractor", Extractor)
    monkeypatch.setattr(train, "F3CLIPFeatureCache", FusionCache)
    monkeypatch.setattr(train, "CLIPFeatureCache", ClipCache)
    monkeypatch.setattr(train, "build_extractor", lambda *args: Extractor())
    monkeypatch.setattr(train, "NemotronLanguageModel", LM)
    args = _args(tmp_path, "run")
    args.backend, args.precompute_clip_cache = "f3-clip", True
    train.run_training(args)
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["precompute_clip_cache"]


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
        "--grounding-loss-weight", "0", "--event-class-loss-weight", "0",
        "--diffusion-loss-normalization", "legacy_per_example",
    ])


@pytest.mark.parametrize(
    ("size", "error"),
    [(0, "must be positive"), (2, "requires --finetune-f3")],
)
def test_f3_window_batch_settings_are_validated(tmp_path, size, error):
    args = _args(tmp_path, "invalid")
    args.f3_window_batch_size = size
    with pytest.raises(ValueError, match=error):
        train.run_training(args)


def _distributed_worker(rank: int, root: str, schedule: str = "constant") -> None:
    torch.set_num_threads(1)
    root_path = Path(root)
    torch.distributed.init_process_group(
        "gloo", init_method=(root_path / "rendezvous").as_uri(), rank=rank, world_size=2,
    )
    try:
        _configure_fakes(setattr)
        args = _args(root_path, "distributed")
        if schedule == "joint":
            train.build_adapter = lambda config: JointTestAdapter()
            train.NemotronLanguageModel = JointTestLanguageModel
            args.mode = "joint"
        if schedule == "global":
            _configure_global_fakes(setattr)
            args.mode = "joint"
            args.diffusion_loss_normalization = "global_answer_tokens"
        if schedule == "cosine":
            args.epochs, args.lr_schedule, args.warmup_ratio = 2, schedule, 0.5
            rates = []
            original_step = torch.optim.AdamW.step

            def step(optimizer, *step_args, **kwargs):
                rates.append(optimizer.param_groups[0]["lr"])
                return original_step(optimizer, *step_args, **kwargs)

            torch.optim.AdamW.step = step
        train._run_training(args, torch.device("cpu"), rank, 2)
        if schedule == "cosine":
            (root_path / f"rates-{rank}.json").write_text(json.dumps(rates))
    finally:
        torch.distributed.destroy_process_group()


def test_cosine_schedule_uses_identical_updates_on_distributed_ranks(tmp_path):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    torch.multiprocessing.start_processes(
        _distributed_worker, args=(str(tmp_path), "cosine"), nprocs=2, start_method="spawn",
    )
    expected = [0.00005, 0.0001, 0.000055, 0.00001]
    for rank in range(2):
        rates = json.loads((tmp_path / f"rates-{rank}.json").read_text())
        assert rates == pytest.approx(expected)


def test_joint_distributed_matches_single_process_with_uneven_batches(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    monkeypatch.setattr(train, "build_adapter", lambda config: JointTestAdapter())
    monkeypatch.setattr(train, "NemotronLanguageModel", JointTestLanguageModel)
    args = _args(tmp_path, "single")
    args.mode = "joint"
    train.run_training(args)
    torch.multiprocessing.start_processes(
        _distributed_worker, args=(str(tmp_path), "joint"), nprocs=2, start_method="spawn",
    )
    single = torch.load(tmp_path / "single" / "adapter.pt", weights_only=True)
    distributed = torch.load(tmp_path / "distributed" / "adapter.pt", weights_only=True)
    for key in single:
        torch.testing.assert_close(single[key], distributed[key], atol=1e-6, rtol=1e-6)
    for path in ("single", "distributed"):
        row = json.loads((tmp_path / path / "train_metrics.jsonl").read_text())
        assert row["train_loss"] == pytest.approx(1.6 * row["train_ar_loss"])


def test_global_diffusion_distributed_matches_uneven_microbatches(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_global_fakes(monkeypatch.setattr)
    args = _args(tmp_path, "single")
    args.mode = "joint"
    args.diffusion_loss_normalization = "global_answer_tokens"
    train.run_training(args)
    torch.multiprocessing.start_processes(
        _distributed_worker, args=(str(tmp_path), "global"), nprocs=2, start_method="spawn",
    )
    single = torch.load(tmp_path / "single" / "adapter.pt", weights_only=True)
    distributed = torch.load(tmp_path / "distributed" / "adapter.pt", weights_only=True)
    for key in single:
        torch.testing.assert_close(single[key], distributed[key], atol=1e-6, rtol=1e-6)
    a = json.loads((tmp_path / "single" / "train_metrics.jsonl").read_text())
    b = json.loads((tmp_path / "distributed" / "train_metrics.jsonl").read_text())
    for key in ("train_diffusion_loss", "validation_diffusion_loss", "validation_loss"):
        assert a[key] == pytest.approx(b[key], rel=1e-6)


def test_global_diffusion_validation_uses_all_answer_tokens(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_global_fakes(monkeypatch.setattr)
    args = _args(tmp_path, "diffusion_global")
    args.mode = "diffusion"
    args.diffusion_loss_normalization = "global_answer_tokens"
    train.run_training(args)
    output = tmp_path / "diffusion_global"
    state = torch.load(output / "adapter.pt", weights_only=True)
    weight, bias = state["linear.weight"].item(), state["linear.bias"].item()
    expected = 2 * (weight * (6 * 8 + 7 * 2 + 8) / 11 + bias)
    record = json.loads((output / "train_metrics.jsonl").read_text())
    assert record["validation_loss"] == pytest.approx(expected)
    progress = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert progress[-1]["mean_loss"] == pytest.approx(record["validation_loss"])
    assert [row for row in progress if row["phase"] == "train"][-1]["mean_loss"] == pytest.approx(
        record["train_loss"]
    )
    config = json.loads((output / "config.json").read_text())
    assert config["diffusion_loss_normalization"] == "global_answer_tokens"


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


def test_f3_grounding_can_be_explicitly_enabled(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    examples = [Example(str(i), f"{i}.npy", "question", f"answer {i}") for i in range(8)]
    monkeypatch.setattr(
        train, "select_train_validation_examples",
        lambda *args, **kwargs: (examples[:5], examples[5:], 0),
    )
    calls = []

    class GroundingLM(LanguageModel):
        device = torch.device("cpu")

        def batch_losses(self, adapter, features, masks, questions, answers, pair_event_roll=False):
            assert pair_event_roll
            calls.append(len(questions))
            matched = adapter(features).square().flatten()
            return torch.cat((matched, matched.roll(1)))

    monkeypatch.setattr(train, "NemotronLanguageModel", GroundingLM)
    args = _args(tmp_path, "grounding")
    args.micro_batch_size = 2
    args.grounding_loss_weight = 0.2
    train.run_training(args)
    config = json.loads((tmp_path / "grounding" / "config.json").read_text())
    assert calls and all(count == 2 for count in calls)
    assert config["micro_batch_size"] == 2
    assert config["grounding_loss_weight"] == pytest.approx(0.2)
    assert config["grounding_margin"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("backend", "mode"),
    [("f3", "diffusion"), ("f3-clip", "diffusion"), ("voxel", "autoregressive")],
)
def test_grounding_defaults_preserve_other_training_modes(tmp_path: Path, monkeypatch, backend: str, mode: str) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    def batch_diffusion_loss(self, adapter, features, mask, questions, answers, eps=1e-3):
        return self.batch_loss(adapter, features, mask, questions, answers)
    monkeypatch.setattr(LanguageModel, "batch_diffusion_loss", batch_diffusion_loss, raising=False)
    if backend == "f3-clip":
        class FusedCache(Cache):
            def get(self, example):
                if self.pending is not None:
                    assert self.pending.pop(0) == example
                f3_features = torch.zeros(1, 3, 640, 480, 32)
                clip_features = torch.zeros(1, 3, 49, 768)
                f3_mask = torch.ones(1, 3, dtype=torch.bool)
                clip_mask = torch.ones(1, 3, dtype=torch.bool)
                return (f3_features, clip_features), (f3_mask, clip_mask)
        monkeypatch.setattr(train, "FeatureCache", FusedCache)
        class FusedAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
            def forward(self, features):
                if isinstance(features, tuple):
                    features = features[0]
                return features.square().mean(dim=-1) * self.weight
        monkeypatch.setattr(train, "build_adapter", lambda config: FusedAdapter())
    args = _args(tmp_path, "other")
    args.backend, args.mode = backend, mode
    args.micro_batch_size = None
    args.grounding_loss_weight = None
    args.event_class_loss_weight = None
    train.run_training(args)
    config = json.loads((tmp_path / "other" / "config.json").read_text())
    assert config["micro_batch_size"] == 1
    assert config["grounding_loss_weight"] == 0
    assert config["event_class_loss_weight"] == 0


def test_grounding_requires_real_pair_capacity_and_can_be_disabled(tmp_path: Path, monkeypatch) -> None:
    args = _args(tmp_path, "run")
    args.grounding_loss_weight = 0.2
    args.micro_batch_size = 1
    with pytest.raises(ValueError, match="use --grounding-loss-weight 0"):
        train.run_training(args)
    args.micro_batch_size = 2
    args.gradient_accumulation_steps = 3
    with pytest.raises(ValueError, match="two examples per rank"):
        train._run_training(args, torch.device("cpu"), rank=0, world_size=2)
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    args.micro_batch_size = 1
    args.grounding_loss_weight = 0
    train.run_training(args)
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["grounding_loss_weight"] == 0


def test_resampler_training_saves_reloadable_configuration(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    real_build_adapter = train.build_adapter
    _configure_fakes(monkeypatch.setattr)
    examples = [
        Example(str(i), f"n{i:08d}/n{i:08d}_1.npy", "question", "answer")
        for i in range(8)
    ]
    monkeypatch.setattr(
        train, "select_train_validation_examples",
        lambda *args, **kwargs: (examples[:5], examples[5:], 0),
    )
    monkeypatch.setattr(train, "build_adapter", real_build_adapter)

    class FeatureCache:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, example):
            return torch.full((2, 640, 480, 4), float(example.id)), torch.tensor([True, False])

    class LM:
        hidden_size = 3
        device = torch.device("cpu")

        def __init__(self, *args, **kwargs):
            pass

        def batch_loss(self, adapter, features, masks, questions, answers, event_encoding=None):
            embeddings, mask = event_encoding if event_encoding is not None else adapter(features, masks)
            assert embeddings.shape == (len(questions), 128, 3)
            assert mask.all()
            return embeddings.square().mean()

        def loss(self, adapter, features, mask, question, answer, event_encoding=None):
            return self.batch_loss(adapter, features[None], mask[None], [question], [answer], event_encoding)

    monkeypatch.setattr(train, "FeatureCache", FeatureCache)
    monkeypatch.setattr(train, "NemotronLanguageModel", LM)
    args = _args(tmp_path, "resampler")
    args.event_class_loss_weight = None
    args.max_windows = 2
    args.adapter_hidden_size, args.attention_heads, args.transformer_layers = 8, 2, 1
    train.run_training(args)
    output = tmp_path / "resampler"
    config = json.loads((output / "config.json").read_text())
    assert (config["adapter_variant"], config["resampler_queries"]) == ("resampler", 128)
    assert config["resampler_architecture"] == "spatial_downsample"
    assert config["f3_raw_features"] is True
    assert config["f3_input_size"] == [640, 480]
    assert config["resampler_classifier_input"] == "latent"
    assert config["resampler_cls_to_lm"] is False
    assert config["event_class_loss_weight"] == 0
    assert not config["event_class_names"]
    assert config["f3_crop_sensor"] is True
    assert config["f3_pool_mode"] == "none"
    adapter = real_build_adapter(config)
    adapter.load_state_dict(torch.load(output / "adapter.pt", weights_only=True), strict=True)


def test_semantic_adaptation_deduplicates_and_selects_by_validation_accuracy(
    tmp_path: Path, monkeypatch,
) -> None:
    from contextlib import contextmanager

    synsets = [f"n{index:08d}" for index in range(1000)]
    synset_path, names_path = tmp_path / "synsets.txt", tmp_path / "names.txt"
    synset_path.write_text("\n".join(synsets) + "\n")
    names_path.write_text("\n".join(f"{synset}\tclass {index}" for index, synset in enumerate(synsets)))
    train_rows = [
        Example("0", f"{synsets[0]}/{synsets[0]}_a.npy", "q", "a"),
        Example("0-duplicate", f"{synsets[0]}/{synsets[0]}_a.npy", "q2", "a2"),
        Example("1", f"{synsets[1]}/{synsets[1]}_b.npy", "q", "b"),
        Example("unlabeled", "driving/clip.npy", "q", "scene"),
    ]
    validation_rows = [
        Example("val-0", f"{synsets[0]}/{synsets[0]}_v.npy", "q", "a"),
        Example("val-1", f"{synsets[1]}/{synsets[1]}_v.npy", "q", "b"),
    ]
    for example in validation_rows:
        path = tmp_path / "validation" / "event_npy" / example.event_data
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, {
            "x": np.array([0, 1]), "y": np.array([0, 1]),
            "t": np.array([0, 1000]), "p": np.array([0, 1]),
        })
    monkeypatch.setattr(train, "load_eventgpt_examples", lambda _: train_rows + validation_rows)
    monkeypatch.setattr(train, "read_reviewed_examples", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        train, "select_train_validation_examples",
        lambda *args, **kwargs: (train_rows, validation_rows, 0),
    )

    class Extractor:
        def __init__(self):
            self.model = torch.nn.Linear(1, 1)

        def enable_training(self):
            self.model.requires_grad_(True)

    extractor = Extractor()
    monkeypatch.setattr(train, "build_extractor", lambda *args: extractor)

    caches = []

    class Cache:
        def __init__(self, extractor, root, *args, **kwargs):
            self.root = root
            self.prefetch_calls = 0
            caches.append(self)

        @contextmanager
        def prefetch(self, examples, workers):
            self.prefetch_calls += 1
            yield

        def get(self, example):
            expected = tmp_path / "validation" if example.id.startswith("val-") else tmp_path
            assert self.root == expected
            target = int(event_class_id(example.event_data)[1:])
            return torch.tensor([float(target)]), torch.tensor([True])

        def get_many(self, examples):
            return [self.get(example) for example in examples]

    monkeypatch.setattr(train, "FeatureCache", Cache)

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(1, 1000)
            self.output_projection = torch.nn.Linear(1, 1)

        def classify(self, features, masks):
            return self.head(features)

    adapter = Classifier()
    initial_projection = adapter.output_projection.weight.detach().clone()
    monkeypatch.setattr(train, "build_adapter", lambda _: adapter)
    monkeypatch.setattr(
        train, "NemotronLanguageModel",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Nemotron must not load")),
    )
    (tmp_path / "annotations.json").write_text("[]")
    test_path = tmp_path / "test.jsonl"
    test_path.write_text("{}\n")
    args = _build_parser().parse_args([
        "semantic-adapt", "--epochs", "2", "--train-limit", "4", "--validation-limit", "2",
        "--freeze-f3-epochs", "1", "--micro-batch-size", "2",
        "--gradient-accumulation-steps", "2", "--log-every", "1",
        "--f3-window-batch-size", "2", "--data-workers", "1",
        "--learning-rate", "1e-3", "--f3-learning-rate", "1e-3",
        "--annotations", str(tmp_path / "annotations.json"), "--data-root", str(tmp_path),
        "--test-jsonl", str(test_path), "--test-count", "1", "--seed", "7",
        "--validation-data-root", str(tmp_path / "validation"),
        "--imagenet-synsets", str(synset_path), "--imagenet-synset-names", str(names_path),
        "--no-f3-compile", "--output-dir", str(tmp_path / "semantic-output"),
        "--save-every-epoch", "--visualize-every-epoch",
    ])
    assert args.cache_dir == "cache/f3"

    train._run_semantic_adaptation(args, torch.device("cpu"), rank=0, world_size=1)

    output = Path(args.output_dir)
    manifest = [json.loads(line) for line in (output / "classification_train.jsonl").read_text().splitlines()]
    assert len(manifest) == 2
    assert [row["label"] for row in manifest] == [0, 1]
    metrics = [json.loads(line) for line in (output / "train_metrics.jsonl").read_text().splitlines()]
    assert [row["training_phase"] for row in metrics] == ["semantic-frozen-f3", "semantic-joint"]
    config = json.loads((output / "config.json").read_text())
    assert config["best_checkpoint_metric"] == "validation_top1_accuracy"
    assert config["resampler_cls_token"] is True
    assert config["resampler_cls_to_lm"] is True
    assert [cache.prefetch_calls for cache in caches] == [2, 2]
    assert [cache.window_batch_size for cache in caches] == [2, 2]
    torch.testing.assert_close(adapter.output_projection.weight, initial_projection)
    assert config["event_class_names"] == synsets
    assert (output / "f3.pt").is_file()
    for epoch in (1, 2):
        checkpoint = output / "checkpoints" / f"epoch_{epoch:03d}"
        assert json.loads((checkpoint / "config.json").read_text())["epoch"] == epoch
        assert (checkpoint / "adapter.pt").is_file() and (checkpoint / "f3.pt").is_file()
        samples = json.loads((output / "visualizations" / f"examples_epoch_{epoch:03d}.json").read_text())
        assert len(samples) == 2 and "class 0" in samples[0]["reference"]
        assert (output / "visualizations" / f"examples_epoch_{epoch:03d}.html").is_file()
    assert (output / "visualizations" / "accuracy.png").is_file()
    assert (output / "visualizations" / "training.png").is_file()


def test_semantic_adaptation_accepts_custom_cache_dir(tmp_path: Path) -> None:
    args = _build_parser().parse_args([
        "semantic-adapt", "--output-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"),
    ])
    assert args.cache_dir == str(tmp_path / "cache")


@pytest.mark.parametrize("validation_matches", [True, False])
def test_semantic_warm_start_allows_different_training_rows_but_checks_validation(
    tmp_path, monkeypatch, validation_matches,
):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    checkpoint = tmp_path / "semantic"
    checkpoint.mkdir()
    validation_ids = ["5", "6", "7"] if validation_matches else ["different"]
    config = {
        "max_windows": 3,
        "f3_model": "640x480x20_patchff_ds1_small",
        "resampler_architecture": "spatial_downsample",
        "split_train_ids_sha256": hashlib.sha256(json.dumps(["other"]).encode()).hexdigest(),
        "split_validation_ids_sha256": hashlib.sha256(json.dumps(validation_ids).encode()).hexdigest(),
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    loaded = []
    monkeypatch.setattr(train, "_initialize_adapter", lambda *args: loaded.append(True))
    args = _args(tmp_path, "instruction")
    args.init_checkpoint = str(checkpoint)
    if validation_matches:
        train.run_training(args)
        assert loaded == [True]
    else:
        with pytest.raises(ValueError, match="split_validation_ids_sha256"):
            train.run_training(args)
        assert not loaded


def test_instruction_epoch_checkpoints_and_prediction_visualizations(tmp_path, monkeypatch):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)

    class GeneratingLanguageModel(LanguageModel):
        def generate(self, adapter, features, mask, question, max_new_tokens):
            return "generated answer", 2, 1

    monkeypatch.setattr(train, "NemotronLanguageModel", GeneratingLanguageModel)
    for index in range(5, 8):
        path = tmp_path / "event_npy" / f"{index}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, {
            "x": np.array([0, 1]), "y": np.array([0, 1]),
            "t": np.array([0, 1000]), "p": np.array([0, 1]),
        })
    args = _args(tmp_path, "instruction")
    args.data_root = str(tmp_path)
    args.epochs = 2
    args.save_every_epoch = True
    args.visualize_every_epoch = True
    args.visualization_examples = 2
    train.run_training(args)
    output = tmp_path / "instruction"
    for epoch in (1, 2):
        config = json.loads((output / "checkpoints" / f"epoch_{epoch:03d}" / "config.json").read_text())
        assert config["epoch"] == epoch
        rows = json.loads((output / "visualizations" / f"examples_epoch_{epoch:03d}.json").read_text())
        assert len(rows) == 2
        assert rows[0]["prediction"] == "generated answer" and rows[0]["reference"] == "answer"
    assert (output / "visualizations" / "training.png").is_file()


def test_joint_training_updates_and_saves_f3(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)

    class Extractor:
        def __init__(self):
            self.model = torch.nn.Linear(1, 1, bias=False)
            self.model.weight.data.fill_(1)
            self.trainable = False

        def enable_training(self):
            self.trainable = True

    class TrainCache:
        def __init__(self, extractor, *args, enabled, **kwargs):
            assert not enabled
            self.extractor = extractor

        def get(self, example):
            return self.extractor.model(torch.tensor([float(example.id) + 1])), torch.tensor([True])

    monkeypatch.setattr(train, "F3FeatureExtractor", Extractor)
    monkeypatch.setattr(train, "build_extractor", lambda *args: Extractor())
    monkeypatch.setattr(train, "FeatureCache", TrainCache)
    args = _args(tmp_path, "joint")
    args.finetune_f3 = True
    args.f3_learning_rate = 0.1
    train.run_training(args)

    checkpoint = tmp_path / "joint"
    assert json.loads((checkpoint / "config.json").read_text())["f3_finetuned"] is True
    state = torch.load(checkpoint / "f3.pt", weights_only=True)
    assert not torch.equal(state["weight"], torch.ones(1, 1))


@pytest.mark.parametrize("best_phase", ["adapter", "joint"])
@pytest.mark.parametrize("schedule", ["constant", "cosine"])
def test_two_stage_training_freezes_then_updates_f3_and_saves_best(
    tmp_path: Path, monkeypatch, best_phase: str, schedule: str,
) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    observed = []
    rates = []
    original_step = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        rates.append([group["lr"] for group in optimizer.param_groups])
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)

    class Extractor:
        def __init__(self):
            self.model = torch.nn.Linear(1, 1, bias=False)
            self.model.weight.data.fill_(1)
            self.model.requires_grad_(False)
            self.trainable = False

        def enable_training(self):
            self.trainable = True
            self.model.requires_grad_(True)

    class TrainCache:
        def __init__(self, extractor, *args, enabled, **kwargs):
            assert not enabled
            self.extractor = extractor

        def get(self, example):
            return self.extractor.model(torch.tensor([1.0])), torch.tensor([True])

    def batch_loss(examples, cache, lm, adapter, *args):
        x, _ = cache.get(examples[0])
        phase = "joint" if cache.extractor.trainable else "adapter"
        observed.append((phase, torch.is_grad_enabled(), cache.extractor.model.weight.item()))
        if not torch.is_grad_enabled():
            return torch.tensor(1.0 if phase == best_phase else 2.0)
        return (adapter(x) - 3).square().mean()

    monkeypatch.setattr(train, "F3FeatureExtractor", Extractor)
    monkeypatch.setattr(train, "build_extractor", lambda *args: Extractor())
    monkeypatch.setattr(train, "FeatureCache", TrainCache)
    monkeypatch.setattr(train, "_batch_loss", batch_loss)
    args = _args(tmp_path, "staged")
    args.finetune_f3, args.freeze_f3_epochs, args.epochs = True, 1, 2
    args.f3_learning_rate = 0.1
    args.lr_schedule, args.warmup_ratio = schedule, 0.5
    train.run_training(args)

    assert [len(group) for group in rates] == [1, 1, 2, 2]
    factors = [0.5, 1.0, 0.55, 0.1] if schedule == "cosine" else [1.0] * 4
    assert [group[0] for group in rates] == pytest.approx([args.learning_rate * f for f in factors])
    assert [group[1] for group in rates[2:]] == pytest.approx([0.1 * f for f in factors[2:]])
    frozen = [weight for phase, _, weight in observed if phase == "adapter"]
    joint = [weight for phase, _, weight in observed if phase == "joint"]
    assert frozen and all(weight == 1 for weight in frozen)
    assert joint[0] == 1 and joint[-1] != 1
    output = tmp_path / "staged"
    records = [json.loads(line) for line in (output / "train_metrics.jsonl").read_text().splitlines()]
    assert [record["training_phase"] for record in records] == ["adapter", "joint"]
    config = json.loads((output / "config.json").read_text())
    assert config["training_phase"] == best_phase
    assert config["f3_finetuned"] is (best_phase == "joint")
    assert (output / "f3.pt").exists() is (best_phase == "joint")


@pytest.mark.parametrize(
    ("finetune", "freeze_epochs", "epochs", "message"),
    [(False, 1, 2, "requires --finetune-f3"), (True, 2, 2, "smaller than epochs"),
     (True, -1, 2, "non-negative")],
)
def test_invalid_two_stage_settings(tmp_path, finetune, freeze_epochs, epochs, message):
    args = _args(tmp_path, "invalid")
    args.finetune_f3, args.freeze_f3_epochs, args.epochs = finetune, freeze_epochs, epochs
    with pytest.raises(ValueError, match=message):
        train.run_training(args)


def test_reverse_time_is_stored_in_checkpoint_config(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    seen = []
    monkeypatch.setattr(train, "build_extractor", lambda config, device: seen.append(config.copy()))
    args = _args(tmp_path, "reverse-time")
    train.run_training(args)
    config = json.loads((tmp_path / "reverse-time" / "config.json").read_text())
    assert seen[0]["f3_reverse_time"] is True
    assert config["f3_reverse_time"] is True
    assert seen[0]["f3_model"] == "640x480x20_patchff_ds1_small"
    assert seen[0]["f3_preserve_aspect_ratio"] is False
    assert config["f3_preserve_aspect_ratio"] is False
    assert seen[0]["f3_sensor_size"] == [640, 480]
    assert config["f3_sensor_size"] == [640, 480]
    assert config["adapter_variant"] == "resampler"
    assert config["resampler_queries"] == 128
    assert config["pool_size"] == 24
    assert config["f3_crop_sensor"] is True
    assert config["f3_pool_mode"] == "none"


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("--adapter-variant standard", "requires the resampler"),
        ("--adapter-variant grounded", "requires the resampler"),
        ("--f3-pool-mode avg", "does not apply"),
        ("--pool-size 24", "does not apply"),
    ],
)
def test_f3_training_rejects_nonmandatory_architecture(tmp_path: Path, option: str, message: str) -> None:
    args = _args(tmp_path, "run")
    parsed = _build_parser().parse_args(["train", *option.split()])
    args.adapter_variant = parsed.adapter_variant
    args.f3_pool_mode = parsed.f3_pool_mode
    args.pool_size = parsed.pool_size
    with pytest.raises(ValueError, match=message):
        train.run_training(args)


@pytest.mark.parametrize(
    ("backend", "options", "source", "expected"),
    [
        ("f3", ["--no-f3-preserve-aspect-ratio"], None, False),
        ("f3", ["--f3-center-sensor"], None, False),
        ("voxel", [], None, False),
        ("clip", [], None, False),
        ("f3", [], {}, False),
        ("f3", [], {"f3_preserve_aspect_ratio": True}, True),
        ("f3", ["--f3-preserve-aspect-ratio"], {}, True),
        ("f3", ["--f3-center-sensor"], {"f3_preserve_aspect_ratio": True}, False),
    ],
)
def test_training_resolves_spatial_convention(
    tmp_path: Path, monkeypatch, backend: str, options: list[str],
    source: dict | None, expected: bool,
) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    if backend == "clip":
        class ClipCache(Cache):
            def get(self, example):
                features, mask = super().get(example)
                return features.unsqueeze(0), mask
        monkeypatch.setattr(train, "FeatureCache", ClipCache)
    seen = []
    monkeypatch.setattr(train, "build_extractor", lambda config, device: seen.append(config.copy()))
    monkeypatch.setattr(train, "_initialize_adapter", lambda *args: None)
    args = _args(tmp_path, "run")
    args.backend = backend
    parsed = _build_parser().parse_args(["train", *options])
    args.f3_preserve_aspect_ratio = parsed.f3_preserve_aspect_ratio
    args.f3_center_sensor = parsed.f3_center_sensor
    if source is not None:
        checkpoint = tmp_path / "source"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text(json.dumps({
            **source, "resampler_architecture": "spatial_downsample", "max_windows": 5,
        }))
        args.init_checkpoint = str(checkpoint)
    train.run_training(args)
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert seen[0]["f3_preserve_aspect_ratio"] is expected
    assert config["f3_preserve_aspect_ratio"] is expected
    assert config["f3_center_sensor"] is args.f3_center_sensor
    assert config["max_windows"] == (5 if source is not None or backend == "voxel" else 3)
    if backend != "f3":
        assert config["adapter_variant"] == ("resampler" if backend == "clip" else "standard")
        assert config["pool_size"] == 8
        assert config["f3_crop_sensor"] is False
        assert config["f3_pool_mode"] == "avg"


def test_warm_start_retains_saved_f3_model_by_default(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    monkeypatch.setattr(train, "_initialize_adapter", lambda *args: None)
    checkpoint = tmp_path / "source"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "f3_model": "1280x720x20_patchff_ds1_small",
        "f3_preserve_aspect_ratio": True,
        "resampler_architecture": "spatial_downsample",
        "max_windows": 5,
    }))
    args = _args(tmp_path, "run")
    args.init_checkpoint = str(checkpoint)
    train.run_training(args)
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["f3_model"] == "1280x720x20_patchff_ds1_small"
    assert config["f3_preserve_aspect_ratio"] is True
    assert config["max_windows"] == 5


def test_explicit_center_and_resize_are_mutually_exclusive(tmp_path: Path) -> None:
    args = _args(tmp_path, "run")
    args.f3_center_sensor = True
    args.f3_preserve_aspect_ratio = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.run_training(args)


@pytest.mark.parametrize("explicit_resize", [False, True])
@pytest.mark.parametrize("sensor_size", [None, [640, 480]])
def test_adapted_f3_keeps_centered_geometry(
    tmp_path: Path, monkeypatch, explicit_resize: bool, sensor_size: list[int] | None,
) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    seen = []
    monkeypatch.setattr(train, "build_extractor", lambda config, device: seen.append(config.copy()))
    monkeypatch.setattr(train, "load_finetuned_f3", lambda *args: None)
    args = _args(tmp_path, "run")
    checkpoint = tmp_path / "encoder"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "stage": "f3-pretraining", "f3_adapted": True,
        "f3_model": "640x480x20_patchff_ds1_small", "window_ms": args.window_ms,
        "f3_sensor_size": sensor_size,
        "test_sha256": hashlib.sha256(b"test").hexdigest(),
        "validation_ids_sha256": hashlib.sha256(json.dumps(["5", "6", "7"]).encode()).hexdigest(),
    }))
    args.f3_checkpoint = str(checkpoint)
    if explicit_resize:
        args.f3_preserve_aspect_ratio = True
        with pytest.raises(ValueError, match="requires sensor centering"):
            train.run_training(args)
    else:
        train.run_training(args)
        assert seen[0]["f3_preserve_aspect_ratio"] is False
        assert seen[0]["f3_center_sensor"] is True
        assert seen[0]["f3_sensor_size"] == sensor_size
        assert json.loads((tmp_path / "run" / "config.json").read_text())["f3_center_sensor"] is True


@pytest.mark.parametrize(
    ("backend", "option", "source", "expected"),
    [
        ("f3", "--no-f3-reverse-time", None, False),
        ("voxel", None, None, False),
        ("clip", None, None, False),
        ("f3", None, {}, False),
        ("f3", None, {"f3_reverse_time": True}, True),
        ("f3", "--f3-reverse-time", {}, True),
        ("f3", "--no-f3-reverse-time", {"f3_reverse_time": True}, False),
    ],
)
def test_training_resolves_time_convention(
    tmp_path: Path, monkeypatch, backend: str, option: str | None,
    source: dict | None, expected: bool,
) -> None:
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    _configure_fakes(monkeypatch.setattr)
    if backend == "clip":
        class ClipCache(Cache):
            def get(self, example):
                features, mask = super().get(example)
                return features.unsqueeze(0), mask
        monkeypatch.setattr(train, "FeatureCache", ClipCache)
    seen = []
    monkeypatch.setattr(train, "build_extractor", lambda config, device: seen.append(config.copy()))
    monkeypatch.setattr(train, "_initialize_adapter", lambda *args: None)
    args = _args(tmp_path, "run")
    args.backend = backend
    if option:
        args.f3_reverse_time = _build_parser().parse_args(["train", option]).f3_reverse_time
    if source is not None:
        checkpoint = tmp_path / "source"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text(json.dumps({
            **source, "resampler_architecture": "spatial_downsample", "max_windows": 5,
        }))
        args.init_checkpoint = str(checkpoint)
    train.run_training(args)
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert seen[0]["f3_reverse_time"] is expected
    assert config["f3_reverse_time"] is expected


def test_grounding_loss_compares_same_text_with_other_event() -> None:
    examples = [
        Example("0", "a.npy", "q0", "a0"),
        Example("1", "b.npy", "q1", "a1"),
        Example("2", "b.npy", "q2", "a2"),
    ]

    class Model:
        device = torch.device("cpu")

        def batch_losses(self, adapter, features, masks, questions, answers, pair_event_roll=False):
            assert features.flatten().tolist() == [1, 2, 3]
            assert questions == ["q0", "q1", "q2"]
            assert pair_event_roll
            return torch.tensor([1.0, 2.0, 3.0, 0.9, 2.2, 0.0])

    loss = train._batch_loss(examples, Cache(), Model(), None, "autoregressive", 0.5, 0.2)
    # The third pair uses the same event twice and is excluded from ranking.
    assert loss.item() == pytest.approx(2.0 + 0.5 * (0.3 / 2))


def test_grounding_loss_skips_identical_answers() -> None:
    examples = [
        Example("0", "a.npy", "q", "Same answer."),
        Example("1", "b.npy", "q", "same answer."),
    ]

    class Model:
        device = torch.device("cpu")

        def batch_loss(self, *args):
            return torch.tensor(1.0)

    assert train._batch_loss(examples, Cache(), Model(), None, "autoregressive", 0.5).item() == 1


@pytest.mark.parametrize("examples", [
    [
        Example("0", "n00000001/n00000001_1.npy", "q", "first"),
        Example("1", "n00000001/n00000001_2.npy", "q", "second"),
    ],
    [
        Example("0", "a.npy", "q", "There is a dog on the grass"),
        Example("1", "b.npy", "q", "There is a dog in the grass"),
    ],
])
def test_grounding_loss_excludes_likely_false_negatives(examples) -> None:
    class Model:
        device = torch.device("cpu")

        def batch_loss(self, *args):
            return torch.tensor(1.0)

    assert train._batch_loss(examples, Cache(), Model(), None, "autoregressive", 0.5).item() == 1


def test_event_class_loss_trains_head_and_ignores_unlabeled_examples() -> None:
    from event_llm.models import GroundedEventAdapter

    examples = [
        Example("0", "n00000001/n00000001_1.npy", "q", "a"),
        Example("1", "other/other_1.npy", "q", "a"),
    ]

    class FeatureCache:
        def get(self, example):
            return torch.randn(1, 2, 2, 4), torch.tensor([True])

    class Model:
        device = torch.device("cpu")

        def batch_loss(self, *args, **kwargs):
            return torch.tensor(0.0)

    adapter = GroundedEventAdapter(
        feature_dim=4, lm_hidden_size=12, max_windows=1, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_event_classes=2,
    )
    loss = train._batch_loss(
        examples, FeatureCache(), Model(), adapter, "autoregressive",
        event_class_loss_weight=0.1, event_class_indices={"n00000001": 0, "n00000002": 1},
    )
    assert loss.item() > 0
    loss.backward()
    assert adapter.event_classifier.weight.grad.abs().sum() > 0
    assert adapter.visual_skip.weight.grad.abs().sum() > 0
    assert event_class_id("event_npy/n00000001/n00000001_1.npy") == "n00000001"
    assert event_class_id("n00000001/n00000002_1.npy") == ""


def test_resampler_class_loss_trains_shared_features_and_skips_unlabeled() -> None:
    from event_llm.models import ResamplerEventAdapter

    examples = [
        Example("0", "n00000001/n00000001_1.npy", "q", "a"),
        Example("1", "other/other_1.npy", "q", "a"),
    ]

    class FeatureCache:
        def get(self, example):
            return torch.ones(1, 2, 2, 4), torch.tensor([True])

    class Model:
        device = torch.device("cpu")

        def batch_loss(self, *args, **kwargs):
            return torch.tensor(0.0)

    adapter = ResamplerEventAdapter(
        feature_dim=4, lm_hidden_size=12, max_windows=1, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_queries=3, num_event_classes=2,
    ).eval()
    indices = {"n00000001": 0, "n00000002": 1}
    features, mask = FeatureCache().get(examples[0])
    expected = torch.nn.functional.cross_entropy(
        adapter.classify(features.unsqueeze(0), mask.unsqueeze(0)), torch.tensor([0])
    ) * 0.1 / 2
    loss = train._batch_loss(
        examples, FeatureCache(), Model(), adapter, "autoregressive",
        event_class_loss_weight=0.1, event_class_indices=indices,
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert adapter.event_classifier.weight.grad.abs().sum() > 0
    assert adapter.cross_attention.in_proj_weight.grad.abs().sum() > 0
    assert adapter.spatial_encoder[0].weight.grad.abs().sum() > 0
    assert adapter.latent_aggregator.layers[0].linear1.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in adapter.output_projection.parameters())
    unlabeled = [Example("1", "other/other_1.npy", "q", "a")] * 2
    assert train._batch_loss(
        unlabeled, FeatureCache(), Model(), adapter, "autoregressive",
        event_class_loss_weight=0.1, event_class_indices=indices,
    ).item() == 0


@pytest.mark.parametrize("backend", ["clip", "f3-clip"])
@pytest.mark.parametrize("mode", ["autoregressive", "diffusion", "joint"])
def test_clip_batch_loss_combines_language_and_classification(backend, mode):
    from event_llm.models import ResamplerEventAdapter

    examples = [
        Example("0", "n00000001/n00000001_1.npy", "q", "a"),
        Example("1", "other/other_1.npy", "q", "a"),
    ]

    class FusedCache:
        def get(self, example):
            f3, clip = torch.ones(1, 2, 2, 4), torch.ones(1, 3, 6)
            mask = torch.tensor([True])
            return ((f3, clip), (mask, mask)) if backend == "f3-clip" else (clip, mask)

    class Model:
        device = torch.device("cpu")

        def batch_loss(self, adapter, features, masks, questions, answers, event_encoding=None):
            if event_encoding is None:
                event_encoding = adapter(features, masks)
            return event_encoding[0].square().mean()

        def batch_diffusion_loss(self, adapter, features, masks, questions, answers,
                                 event_encoding=None, eps=1e-3, block_size=None):
            return self.batch_loss(adapter, features, masks, questions, answers, event_encoding)

    adapter = ResamplerEventAdapter(
        feature_dim=4 if backend == "f3-clip" else 0,
        clip_feature_dim=6, lm_hidden_size=12, max_windows=1, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_queries=128, num_event_classes=1000, cls_token=True, clip_num_patches=3,
    ).eval()
    features, masks = FusedCache().get(examples[0])
    if backend == "f3-clip":
        batched_features = tuple(torch.stack([part, part]) for part in features)
        batched_masks = tuple(torch.stack([part, part]) for part in masks)
    else:
        batched_features = torch.stack([features, features])
        batched_masks = torch.stack([masks, masks])
    embeddings, _, logits = adapter.forward_with_classification(batched_features, batched_masks)
    assert embeddings.shape == (2, 128, 12) and logits.shape == (2, 1000)
    class_weight = 0.3 if mode == "diffusion" else 0.2
    expected = (1.3 if mode == "joint" else 1.0) * embeddings.square().mean() + class_weight * torch.nn.functional.cross_entropy(
        logits[:1], torch.tensor([0]), reduction="sum",
    ) / 2
    loss = train._batch_loss(
        examples, FusedCache(), Model(), adapter, mode,
        event_class_loss_weight=class_weight, event_class_indices={"n00000001": 0},
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert adapter.clip_projection.weight.grad.abs().sum() > 0
    assert adapter.event_classifier.weight.grad.abs().sum() > 0
    assert adapter.output_projection[1].weight.grad.abs().sum() > 0
    adapter.zero_grad(set_to_none=True)
    unlabeled = [examples[1], examples[1]]
    unlabeled_loss = train._batch_loss(
        unlabeled, FusedCache(), Model(), adapter, mode,
        event_class_loss_weight=class_weight, event_class_indices={"n00000001": 0},
    )
    unlabeled_loss.backward()
    assert adapter.event_classifier.weight.grad is None
    assert adapter.clip_projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("backend", "classification_weight"),
    [("f3", 0.0), ("clip", 0.0), ("clip", 0.3), ("f3-clip", 0.0), ("f3-clip", 0.3), ("event-clip", 0.3)],
)
def test_comparison_training_saves_reloadable_single_stage_checkpoint(
    tmp_path, monkeypatch, backend, classification_weight,
):
    (tmp_path / "annotations.json").write_text("[]")
    (tmp_path / "test.jsonl").write_text("test")
    real_build_adapter = train.build_adapter
    _configure_fakes(monkeypatch.setattr)
    examples = [
        Example(str(i), f"n{i:08d}/n{i:08d}_1.npy", "question", "answer")
        for i in range(3)
    ]
    monkeypatch.setattr(
        train, "select_train_validation_examples",
        lambda *args, **kwargs: (examples[:2], examples[2:], 0),
    )
    monkeypatch.setattr(train, "build_adapter", real_build_adapter)

    class FusedCache:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, example):
            f3, clip = torch.ones(1, 640, 480, 1), torch.ones(1, 49, 6)
            mask = torch.tensor([True])
            if backend == "event-clip":
                return (torch.ones(1, 640, 480, 20, dtype=torch.float16), clip), (mask, mask)
            if backend == "f3-clip":
                return (f3, clip), (mask, mask)
            return (f3 if backend == "f3" else clip), mask

    class LM:
        hidden_size = 3
        device = torch.device("cpu")

        def __init__(self, *args, **kwargs):
            pass

        def batch_loss(self, adapter, features, masks, questions, answers, event_encoding=None):
            embeddings, mask = event_encoding if event_encoding is not None else adapter(features, masks)
            assert embeddings.shape == (len(questions), 128, 3) and mask.all()
            return embeddings.square().mean()

        def loss(self, adapter, features, masks, question, answer, event_encoding=None):
            features = (tuple(part.unsqueeze(0) for part in features)
                        if isinstance(features, tuple) else features.unsqueeze(0))
            masks = (tuple(part.unsqueeze(0) for part in masks)
                     if isinstance(masks, tuple) else masks.unsqueeze(0))
            return self.batch_loss(adapter, features, masks, [question], [answer], event_encoding)

    monkeypatch.setattr(train, "FeatureCache", FusedCache)
    monkeypatch.setattr(train, "NemotronLanguageModel", LM)
    args = _args(tmp_path, "fused")
    args.backend = backend
    args.grounding_loss_weight = None
    args.event_class_loss_weight = classification_weight
    args.max_windows = 1
    args.adapter_hidden_size, args.attention_heads, args.transformer_layers = 8, 2, 1
    train.run_training(args)
    output = tmp_path / "fused"
    config = json.loads((output / "config.json").read_text())
    assert config["event_class_names"] == (
        ["n00000000", "n00000001"] if classification_weight else []
    )
    assert config["event_class_loss_weight"] == classification_weight
    assert config["grounding_loss_weight"] == 0
    assert config["resampler_cls_token"] == bool(classification_weight)
    assert not config["resampler_cls_to_lm"]
    assert config["resampler_queries"] == 128
    assert config["clip_num_patches"] == (49 if backend != "f3" else 0)
    assert not config["finetune_f3"]
    restored = real_build_adapter(config)
    restored.load_state_dict(torch.load(output / "adapter.pt", weights_only=True), strict=True)
    expected = {"f3": 300 if backend != "clip" else 0, "clip": 49 if backend != "f3" else 0}
    expected["total"] = expected["f3"] + expected["clip"]
    if backend == "event-clip":
        expected["event"] = expected.pop("f3")
        assert config["resampler_architecture"] == "spatial_downsample"
        assert (config["event_voxel_size"], config["event_time_bins"], config["feature_dim"]) == ([640, 480], 20, 20)
        assert config["event_voxel_polarity"] is False and config["event_voxel_bin_convention"]
    assert config["input_tokens_per_window"] == expected
    assert config["max_input_tokens"] == expected["total"]
    assert config["trainable_parameter_count"] == sum(p.numel() for p in restored.parameters())
    metrics = json.loads((output / "train_metrics.jsonl").read_text())
    assert metrics["training_examples_per_second"] > 0
    assert metrics["rank0_train_peak_allocated_gib"] is None


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (["--finetune-f3"], "require a frozen F3 backbone"),
        (["--grounding-loss-weight", "0.2"], "does not use grounding"),
        (["--event-class-loss-weight", "0.3", "--no-resampler-cls-token"], "dedicated CLS query"),
        (["--event-class-loss-weight", "0.3", "--resampler-cls-to-lm"], "dedicated CLS query"),
        (["--resampler-cls-to-lm"], "language queries only"),
        (["--resampler-queries", "10"], "requires 128 language queries"),
    ],
)
@pytest.mark.parametrize("backend", ["clip", "f3-clip", "event-clip"])
def test_clip_training_rejects_incompatible_settings(tmp_path, options, error, backend):
    if backend == "clip" and options == ["--finetune-f3"]:
        error = "F3 fine-tuning requires"
    args = _args(tmp_path, "invalid")
    args.backend = backend
    args.event_class_loss_weight = None
    extra = _build_parser().parse_args(["train", "--backend", "f3-clip", *options])
    for option in ("finetune_f3", "grounding_loss_weight", "event_class_loss_weight",
                   "resampler_cls_token", "resampler_cls_to_lm", "resampler_queries"):
        value = getattr(extra, option)
        if value is not None:
            setattr(args, option, value)
    with pytest.raises(ValueError, match=error):
        train.run_training(args)


@pytest.mark.parametrize(
    ("variant", "classifier_input", "batch_size", "grounding"),
    [
        ("resampler", "latent", 1, False),
        ("resampler", "latent", 2, False),
        ("resampler", "latent", 2, True),
        ("resampler", "projected", 2, True),
        ("grounded", "projected", 2, True),
    ],
)
def test_language_and_classification_share_one_adapter_pass(
    variant, classifier_input, batch_size, grounding,
) -> None:
    from event_llm.models import GroundedEventAdapter, ResamplerEventAdapter

    examples = [
        Example(str(i), f"n0000000{i + 1}/n0000000{i + 1}_1.npy", f"q{i}", f"a{i}")
        for i in range(batch_size)
    ]

    class FeatureCache:
        def get(self, example):
            return torch.randn(1, 2, 2, 4), torch.tensor([True])

    class Model:
        device = torch.device("cpu")

        def loss(self, adapter, features, mask, question, answer, event_encoding=None):
            assert event_encoding is not None
            return event_encoding[0].square().mean()

        def batch_loss(self, adapter, features, masks, questions, answers, event_encoding=None):
            assert event_encoding is not None
            return event_encoding[0].square().mean()

        def batch_losses(
            self, adapter, features, masks, questions, answers, pair_event_roll=False,
            event_encoding=None,
        ):
            assert pair_event_roll and event_encoding is not None
            values = event_encoding[0].square().mean(dim=(1, 2))
            return torch.cat((values, values.roll(1)))

    common = dict(
        feature_dim=4, lm_hidden_size=12, max_windows=1, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_event_classes=2,
    )
    if variant == "resampler":
        adapter = ResamplerEventAdapter(**common, num_queries=3, classifier_input=classifier_input)
        encoder = adapter.spatial_encoder
    else:
        adapter = GroundedEventAdapter(**common)
        encoder = adapter.temporal_aggregator
    calls = []
    encoder.register_forward_hook(lambda *args: calls.append(1))
    loss = train._batch_loss(
        examples, FeatureCache(), Model(), adapter, "autoregressive",
        grounding_loss_weight=0.2 if grounding else 0,
        event_class_loss_weight=0.1,
        event_class_indices={"n00000001": 0, "n00000002": 1},
    )
    assert len(calls) == 1
    loss.backward()
    assert adapter.event_classifier.weight.grad.abs().sum() > 0
    projector = adapter.output_projection[-1] if variant == "resampler" else adapter.output_projection
    assert projector.weight.grad.abs().sum() > 0
    first_parameter = next(encoder.parameters())
    assert first_parameter.grad is not None and first_parameter.grad.abs().sum() > 0


def test_warmstart_resampler_with_class_head_and_reload(tmp_path: Path) -> None:
    from event_llm.baselines import build_adapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 1, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
        "adapter_variant": "resampler", "resampler_queries": 3, "event_class_names": [],
    }
    original = build_adapter(config).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    target_config = {
        **config, "resampler_classifier_input": "latent",
        "event_class_names": ["n00000001", "n00000002"],
    }
    target = build_adapter(target_config).eval()
    train._initialize_adapter(target, target_config, tmp_path, "same")
    features, mask = torch.randn(1, 1, 2, 2, 4), torch.tensor([[True]])
    torch.testing.assert_close(target(features, mask)[0], original(features, mask)[0])
    restored = build_adapter(target_config).eval()
    assert restored.event_classifier.in_features == config["adapter_hidden_size"]
    restored.load_state_dict(target.state_dict(), strict=True)
    torch.testing.assert_close(restored.classify(features, mask), target.classify(features, mask))
    (tmp_path / "config.json").write_text(json.dumps(target_config))
    torch.save(target.state_dict(), tmp_path / "adapter.pt")
    with pytest.raises(ValueError, match="vocabulary"):
        train._initialize_adapter(
            restored, {**target_config, "event_class_names": ["n00000003", "n00000004"]},
            tmp_path, "same",
        )
    with pytest.raises(ValueError, match="classifier input"):
        train._initialize_adapter(
            restored, {**target_config, "resampler_classifier_input": "projected"},
            tmp_path, "same",
        )


def test_legacy_resampler_classifier_checkpoint_remains_compatible(tmp_path: Path) -> None:
    from event_llm.baselines import build_adapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 1, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
        "adapter_variant": "resampler", "resampler_queries": 3,
        "event_class_names": ["n00000001", "n00000002"],
    }
    original = build_adapter(config).eval()
    assert original.classifier_input == "projected"
    assert original.event_classifier.in_features == config["lm_hidden_size"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    restored = build_adapter(config).eval()
    train._initialize_adapter(restored, config, tmp_path, "same")
    features, mask = torch.randn(1, 1, 2, 2, 4), torch.tensor([[True]])
    torch.testing.assert_close(restored.classify(features, mask), original.classify(features, mask))


def test_initialize_standard_checkpoint_as_grounded(tmp_path: Path) -> None:
    from event_llm.models import EventAdapter, GroundedEventAdapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 2, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
    }
    keys = ("feature_dim", "lm_hidden_size", "max_windows", "pool_size",
            "adapter_hidden_size", "attention_heads", "transformer_layers")
    adapter_args = {key: config[key] for key in keys}
    original = EventAdapter(**adapter_args)
    target = GroundedEventAdapter(**adapter_args)
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    train._initialize_adapter(target, {**config, "adapter_variant": "grounded"}, tmp_path, "same")
    assert torch.equal(target.input_projection.weight, original.input_projection.weight)
    assert torch.count_nonzero(target.visual_skip.weight) == 0
    classified = GroundedEventAdapter(**adapter_args, num_event_classes=2)
    train._initialize_adapter(
        classified, {**config, "adapter_variant": "grounded",
                     "event_class_names": ["n00000001", "n00000002"]}, tmp_path, "same",
    )
    assert torch.equal(classified.input_projection.weight, original.input_projection.weight)
    with pytest.raises(ValueError, match="same fixed test"):
        train._initialize_adapter(target, config, tmp_path, "different")


@pytest.mark.parametrize("grounded", [False, True])
def test_initialize_adapter_with_new_polarity_channels(tmp_path: Path, grounded: bool) -> None:
    from event_llm.models import EventAdapter, GroundedEventAdapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 1, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
        "adapter_variant": "grounded" if grounded else "standard",
    }
    keys = ("feature_dim", "lm_hidden_size", "max_windows", "pool_size",
            "adapter_hidden_size", "attention_heads", "transformer_layers")
    args = {key: config[key] for key in keys}
    cls = GroundedEventAdapter if grounded else EventAdapter
    original = cls(**args).eval()
    if grounded:
        torch.nn.init.normal_(original.visual_skip.weight)
    target_args = {**args, "feature_dim": 6}
    if grounded:
        target_args["polarity_channels"] = 2
    target = cls(**target_args).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    train._initialize_adapter(
        target, {**config, "feature_dim": 6, "f3_polarity_features": True}, tmp_path, "same",
    )
    features = torch.randn(1, 1, 2, 2, 4)
    extended = torch.cat((features, torch.rand(1, 1, 2, 2, 2)), dim=-1)
    mask = torch.tensor([[True]])
    assert torch.allclose(original(features, mask)[0], target(extended, mask)[0], atol=1e-6)
    assert torch.count_nonzero(target.input_projection.weight[:, -2:]) == 0
    target(extended, mask)[0].square().mean().backward()
    assert target.input_projection.weight.grad[:, -2:].abs().sum() > 0


def test_initialize_adapter_with_resized_spatial_embeddings(tmp_path: Path) -> None:
    from event_llm.models import EventAdapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 2, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
    }
    keys = ("feature_dim", "lm_hidden_size", "max_windows", "pool_size",
            "adapter_hidden_size", "attention_heads", "transformer_layers")
    args = {key: config[key] for key in keys}
    original = EventAdapter(**args).eval()
    target = EventAdapter(**{**args, "pool_size": 4}).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    target_config = {**config, "pool_size": 4}
    with pytest.raises(ValueError, match="pool_size"):
        train._initialize_adapter(target, target_config, tmp_path, "same")
    train._initialize_adapter(
        target, {**target_config, "resize_spatial_embeddings": True}, tmp_path, "same",
    )
    expected = torch.nn.functional.interpolate(
        original.spatial_embedding.reshape(1, 2, 2, 16).permute(0, 3, 1, 2),
        size=(4, 4), mode="bilinear", align_corners=False,
    ).permute(0, 2, 3, 1).reshape(1, 16, 16)
    assert torch.allclose(target.spatial_embedding, expected)
    assert target.position_embedding.shape == (1, 32, 16)
    output, mask = target(torch.randn(1, 2, 4, 4, 4), torch.tensor([[True, False]]))
    assert output.shape == (1, 32, 12)
    assert mask.sum() == 16


def test_resampler_warm_start_resizes_spatial_embedding(tmp_path: Path) -> None:
    from event_llm.models import ResamplerEventAdapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 2, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
        "adapter_variant": "resampler", "resampler_queries": 3,
        "resampler_architecture": "conv_mlp",
    }
    keys = ("feature_dim", "lm_hidden_size", "max_windows", "pool_size",
            "adapter_hidden_size", "attention_heads", "transformer_layers")
    kwargs = {key: config[key] for key in keys}
    original = ResamplerEventAdapter(**kwargs, num_queries=3)
    target = ResamplerEventAdapter(**{**kwargs, "pool_size": 4}, num_queries=3)
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    target_config = {**config, "pool_size": 4, "resize_spatial_embeddings": True}
    train._initialize_adapter(target, target_config, tmp_path, "same")
    assert target.spatial_embedding.shape == (1, 16, 16)
    torch.testing.assert_close(target.queries, original.queries)
    with pytest.raises(ValueError, match="query count"):
        train._initialize_adapter(target, {**target_config, "resampler_queries": 4}, tmp_path, "same")
    with pytest.raises(ValueError, match="architecture"):
        train._initialize_adapter(target, {**target_config, "resampler_architecture": "legacy"}, tmp_path, "same")


def test_cls_token_semantic_checkpoint_warm_starts_stage_two(tmp_path: Path) -> None:
    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 2, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
        "adapter_variant": "resampler", "resampler_queries": 3,
        "resampler_architecture": "legacy", "resampler_cls_token": True,
        "resampler_classifier_input": "latent",
        "event_class_names": [f"n{index:08d}" for index in range(1000)],
    }
    original = train.build_adapter(config).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    target = train.build_adapter(config).eval()
    train._initialize_adapter(target, config, tmp_path, "same")
    torch.testing.assert_close(target.cls_query, original.cls_query)
    torch.testing.assert_close(target.event_classifier.weight, original.event_classifier.weight)
    features = torch.randn(1, 2, 2, 2, 4)
    mask = torch.tensor([[True, True]])
    torch.testing.assert_close(target.classify(features, mask), original.classify(features, mask))
    upgraded_config = {**config, "resampler_cls_to_lm": True}
    upgraded = train.build_adapter(upgraded_config).eval()
    train._initialize_adapter(upgraded, upgraded_config, tmp_path, "same")
    assert original(features, mask)[0].shape[1] == 3
    assert upgraded(features, mask)[0].shape[1] == 4
    torch.testing.assert_close(upgraded.classify(features, mask), original.classify(features, mask))


def test_conv_resampler_warm_start_adds_polarity_channels(tmp_path: Path) -> None:
    from event_llm.baselines import build_adapter

    config = {
        "feature_dim": 4, "lm_hidden_size": 12, "max_windows": 1, "pool_size": 2,
        "adapter_hidden_size": 16, "attention_heads": 4, "transformer_layers": 1,
        "backend": "f3", "f3_model": "f3", "window_ms": 20,
        "lm_model": "lm", "mode": "autoregressive", "test_sha256": "same",
        "adapter_variant": "resampler", "resampler_queries": 3,
        "resampler_architecture": "conv_mlp",
    }
    original = build_adapter(config).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    torch.save(original.state_dict(), tmp_path / "adapter.pt")
    target_config = {**config, "feature_dim": 6, "f3_polarity_features": True}
    target = build_adapter(target_config).eval()
    train._initialize_adapter(target, target_config, tmp_path, "same")
    features = torch.randn(1, 1, 2, 2, 4)
    extended = torch.cat((features, torch.rand(1, 1, 2, 2, 2)), dim=-1)
    mask = torch.tensor([[True]])
    torch.testing.assert_close(original(features, mask)[0], target(extended, mask)[0])
    assert torch.count_nonzero(target.spatial_encoder[0].weight[:, -2:]) == 0
