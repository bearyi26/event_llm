import hashlib
import json
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from event_llm import f3_pretrain
from event_llm.baselines import load_finetuned_f3
from event_llm.cli import _build_parser
from event_llm.data import Example
from event_llm.f3_pretrain import (
    F3PredictionBatch, UnusablePair, make_prediction_pair, prediction_target, voxel_focal_loss,
)
from event_llm.models import F3FeatureExtractor, FeatureCache, f3_batched_spatial_features


def _events():
    return {
        "x": np.array([0, 1, 1, 0, 1, 0, 1]),
        "y": np.array([0, 1, 1, 0, 1, 0, 1]),
        "t": np.array([100_000, 100_001, 119_999, 120_000, 120_999, 139_999, 140_000]),
        "p": np.array([0, 1, 0, 1, 0, 1, 0]),
    }


class TinyF3(torch.nn.Module):
    w, h, T, feature_size = 4, 3, 20, 2
    variable_mode, use_upsampling, use_decoder_block = True, False, False
    run_downsampled = None

    def __init__(self):
        super().__init__()
        self.multi_hash_encoder = torch.nn.Linear(4, 2, bias=False)
        self.downsample_layers = torch.nn.ModuleList([torch.nn.Identity()])
        self.stages = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Conv2d(2, 2, 3, padding=1), torch.nn.GELU()),
        ])
        self.pred = torch.nn.Conv2d(2, 20, 1)

    def unpatchify(self, values):
        return values.permute(0, 2, 3, 1)

    def forward(self, points, counts):
        assert counts.numel() == 1
        encoded = self.multi_hash_encoder(points[None])[0]
        x = (points[:, 0] * self.w).round().long().clamp(0, self.w - 1)
        y = (points[:, 1] * self.h).round().long().clamp(0, self.h - 1)
        field = encoded.new_zeros(self.w, self.h, 2)
        field.index_put_((x, y), encoded, accumulate=True)
        spatial = self.stages[0](field.permute(2, 0, 1)[None])
        return self.unpatchify(self.pred(spatial)), spatial.permute(0, 2, 3, 1)


@pytest.mark.parametrize("counts", [[3, 2], [3, 2, 1]])
def test_real_batch_matches_sequential_outputs_and_gradients_without_cross_sample_events(counts):
    torch.manual_seed(7)
    original = TinyF3()
    batched = copy.deepcopy(original)
    points = torch.rand(sum(counts), 4)
    points[0, :2] = 1.0
    points[1, :2] = 1.0
    expected = []
    start = 0
    for count in counts:
        expected.append(original(points[start:start + count], torch.tensor([count])))
        start += count
    expected_logits = torch.cat([result[0] for result in expected])
    expected_features = torch.cat([result[1] for result in expected])
    logits, features = F3PredictionBatch(batched)(points, torch.tensor(counts))
    torch.testing.assert_close(logits, expected_logits)
    torch.testing.assert_close(features, expected_features)
    (logits.square().mean() + features.square().mean()).backward()
    (expected_logits.square().mean() + expected_features.square().mean()).backward()
    for left, right in zip(original.parameters(), batched.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("window_batch_size", [2, 3])
@pytest.mark.parametrize("polarity", [False, True])
@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_joint_f3_window_batches_match_sequential_features_and_gradients(
    tmp_path, window_batch_size, polarity, gradient_checkpointing,
):
    event_root = tmp_path / "event_npy"
    event_root.mkdir()
    paths = [event_root / "first.npy", event_root / "second.npy"]
    np.save(paths[0], {
        "x": np.array([0, 3, 3, 1]), "y": np.array([0, 2, 2, 1]),
        "t": np.array([0, 1, 41_000, 41_001]), "p": np.array([0, 1, 0, 1]),
    })
    np.save(paths[1], {
        "x": np.array([0, 1, 1]), "y": np.array([0, 1, 1]),
        "t": np.array([0, 21_000, 21_001]), "p": np.array([1, 0, 1]),
    })
    torch.manual_seed(7)
    original = TinyF3().eval()
    batched = copy.deepcopy(original)

    def extractor(model):
        result = F3FeatureExtractor.__new__(F3FeatureExtractor)
        result.model, result.device = model, torch.device("cpu")
        result.window_ms, result.max_windows, result.pool_size = 20, 3, 2
        result.sensor_size = None
        result.preserve_aspect_ratio, result.center_sensor = True, False
        result.reverse_time, result.crop_sensor, result.pool_mode = True, True, "avgmax"
        result.polarity_features, result.trainable = polarity, True
        result.gradient_checkpointing = gradient_checkpointing
        return result

    sequential = [extractor(original).extract(path) for path in paths]
    cache = FeatureCache(extractor(batched), tmp_path, tmp_path / "cache", enabled=False)
    cache.window_batch_size = window_batch_size
    examples = [Example(str(i), path.name, "question", "answer") for i, path in enumerate(paths)]
    actual = cache.get_many(examples)
    for (expected, expected_mask), (features, mask) in zip(sequential, actual, strict=True):
        assert torch.equal(mask, expected_mask)
        torch.testing.assert_close(features, expected, rtol=1e-3, atol=1e-4)
    sum(features.float().square().sum() for features, _ in sequential).backward()
    sum(features.float().square().sum() for features, _ in actual).backward()
    for left, right in zip(original.parameters(), batched.parameters(), strict=True):
        if left.grad is None:
            assert right.grad is None
        else:
            torch.testing.assert_close(left.grad, right.grad, rtol=2e-3, atol=2e-5)


@pytest.mark.parametrize("window_batch_size", [1, 2])
def test_f3_prefetch_overlaps_cpu_preparation_preserves_order_and_gradients(tmp_path, window_batch_size):
    import threading

    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model = torch.nn.Linear(1, 1, bias=False)
    extractor.trainable = True
    ready = threading.Event()
    main_thread = threading.get_ident()
    calls = []

    def prepare(path):
        assert threading.get_ident() != main_thread
        calls.append(path.name)
        if path.name == "1.npy":
            ready.set()
        return [(0, np.array([[float(path.stem)]], dtype=np.float32), None)]

    def extract(windows):
        assert threading.get_ident() == main_thread
        value = torch.from_numpy(windows[0][1])
        return extractor.model(value), torch.tensor([True])

    extractor._prepare_windows = prepare
    extractor.extract_prepared = extract
    extractor.extract_prepared_batch = lambda batches, size: [extract(batch) for batch in batches]
    cache = FeatureCache(extractor, tmp_path, tmp_path / "cache", enabled=False)
    cache.window_batch_size = window_batch_size
    examples = [Example(str(i), f"{i}.npy", "q", "a") for i in range(5)]
    (tmp_path / "event_npy").mkdir()
    for example in examples:
        (tmp_path / "event_npy" / example.event_data).touch()
    with cache.prefetch(examples, workers=1):
        assert ready.wait(timeout=5), "Second file should be prepared before the first GPU request"
        outputs = cache.get_many(examples[:2]) + cache.get_many(examples[2:])
    assert calls == [f"{i}.npy" for i in range(5)]
    assert cache._pending is None
    expected = extractor.model(torch.arange(5, dtype=torch.float32).reshape(-1, 1))
    torch.testing.assert_close(torch.cat([value for value, _ in outputs]), expected)
    sum(value.sum() for value, _ in outputs).backward()
    torch.testing.assert_close(extractor.model.weight.grad, torch.tensor([[10.]]))


def test_f3_prefetch_propagates_loader_errors_and_cleans_up(tmp_path):
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.trainable = True

    def fail(path):
        raise ValueError(f"Bad event file: {path.name}")

    extractor._prepare_windows = fail
    (tmp_path / "event_npy").mkdir()
    path = tmp_path / "event_npy" / "bad.npy"
    path.touch()
    example = Example("bad", path.name, "q", "a")
    cache = FeatureCache(extractor, tmp_path, tmp_path / "cache", enabled=False)
    with pytest.raises(ValueError, match="Bad event file"):
        with cache.prefetch([example], workers=1):
            cache.get(example)
    assert cache._pending is None


@pytest.mark.parametrize("batched", [False, True])
def test_f3_feature_storage_is_float16_and_preserves_gradients(batched):
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.trainable = True
    extractor.device = torch.device("cpu")
    extractor.max_windows = 1
    extractor.polarity_features = False
    extractor.scale = torch.nn.Parameter(torch.tensor(1.0))
    extractor._window_features = lambda points, counts, region: (
        extractor.scale.expand(2, 2, 1), region,
    )
    extractor._window_features_batch = lambda points, counts, regions: (
        extractor.scale.expand(len(regions), 2, 2, 1), regions,
    )
    prepared = [(0, np.zeros((1, 4), dtype=np.float32), None)]
    extract = lambda: (
        extractor.extract_prepared_batch([prepared], 2)[0]
        if batched else extractor.extract_prepared(prepared)
    )
    features, mask = extract()
    assert features.dtype == torch.float16 and mask.tolist() == [True]
    features.float().sum().backward()
    assert extractor.scale.grad.item() == pytest.approx(4.0)
    with torch.no_grad():
        validation_features, _ = extract()
    assert validation_features.dtype == torch.float16
    extractor.trainable = False
    frozen_features, _ = extract()
    assert frozen_features.dtype == torch.float16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batched", [False, True])
def test_frozen_f3_keeps_extracted_features_on_gpu_by_default(tmp_path, batched):
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.device = torch.device("cuda:0")
    extractor.trainable, extractor.polarity_features = False, False
    extractor.max_windows, extractor.window_ms, extractor.pool_size = 2, 20, 2
    extractor.model_name = "f3-device-test"
    extractor._window_features = lambda points, counts, region: (
        torch.ones(2, 2, 1, device=extractor.device), region,
    )
    extractor._window_features_batch = lambda points, counts, regions: (
        torch.ones(len(regions), 2, 2, 1, device=extractor.device), regions,
    )
    prepared = [(0, np.zeros((1, 4), dtype=np.float32), None)]
    features, mask = (
        extractor.extract_prepared_batch([prepared], 2)[0]
        if batched else extractor.extract_prepared(prepared)
    )
    assert features.device == mask.device == extractor.device
    assert mask.tolist() == [True, False]
    extractor.extract = lambda path: (features, mask)
    (tmp_path / "event_npy").mkdir()
    (tmp_path / "event_npy" / "event.npy").touch()
    example = Example("0", "event.npy", "q", "a")
    cache = FeatureCache(extractor, tmp_path, tmp_path / "cache")
    fresh, cached = cache.get(example), cache.get(example)
    assert all(tensor.device == extractor.device for tensor in (*fresh, *cached))
    payload = torch.load(next((tmp_path / "cache").glob("*.pt")), weights_only=True)
    assert payload["features"].device.type == payload["window_mask"].device.type == "cpu"


def test_compiled_window_batch_can_import_hub_encoder(tmp_path, monkeypatch):
    import importlib.util
    import sys

    name = "test_event_llm_f3_hub"
    source = tmp_path / f"{name}.py"
    source.write_text(
        "import torch\n"
        "class Encoder(torch.nn.Module):\n"
        "    def forward(self, points):\n"
        "        return torch.sin(points[..., :2])\n"
        "class Model(torch.nn.Module):\n"
        "    w, h = 4, 3\n"
        "    variable_mode, use_upsampling, run_downsampled = True, False, None\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.multi_hash_encoder = Encoder()\n"
        "        self.downsample_layers = torch.nn.ModuleList([torch.nn.Identity()])\n"
        "        self.stages = torch.nn.ModuleList([torch.nn.Identity()])\n"
        "    def forward(self, points, counts):\n"
        "        return self.multi_hash_encoder(points)\n"
    )
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delitem(sys.modules, name, raising=False)
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model = module.Model()
    extractor.pool_size = 2
    extractor.raw_features = False
    extractor._batch_forward = torch.compile(f3_batched_spatial_features, backend="eager", fullgraph=True)
    points = torch.rand(5, 4, requires_grad=True)
    counts = torch.tensor([2, 3])
    expected = f3_batched_spatial_features(extractor.model, points, counts).permute(0, 2, 3, 1)
    try:
        actual, _ = extractor._window_features_batch(points, counts, [None, None])
        assert name in sys.modules
        torch.testing.assert_close(actual, torch.stack([
            extractor._pool_field(expected[i:i + 1], None)[0] for i in range(2)
        ]))
        actual.sum().backward()
        assert points.grad is not None and torch.isfinite(points.grad).all()
    finally:
        sys.modules.pop(name, None)


def test_unpooled_f3_window_batches_match_sequential_features_and_gradients(tmp_path):
    class VgaTinyF3(TinyF3):
        w, h = 640, 480

        def forward(self, points, counts):
            return f3_batched_spatial_features(self, points, counts).permute(0, 2, 3, 1)

    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([0, 639, 100]), "y": np.array([0, 479, 200]),
        "t": np.array([0, 1000, 21_000]), "p": np.array([0, 1, 0]),
    })
    original = VgaTinyF3().eval()
    batched = copy.deepcopy(original)

    def extractor(model):
        result = F3FeatureExtractor.__new__(F3FeatureExtractor)
        result.model, result.device = model, torch.device("cpu")
        result.window_ms, result.max_windows, result.pool_size = 20, 2, 24
        result.sensor_size = (640, 480)
        result.preserve_aspect_ratio, result.center_sensor = False, False
        result.reverse_time, result.crop_sensor, result.pool_mode = True, True, "none"
        result.polarity_features, result.trainable, result.raw_features = False, True, True
        return result

    expected, expected_mask = extractor(original).extract(path)
    actual, mask = extractor(batched).extract_batch([path], 2)[0]
    assert actual.shape == (2, 640, 480, 2)
    assert torch.equal(mask, expected_mask)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
    expected.float().square().sum().backward()
    actual.float().square().sum().backward()
    for left, right in zip(original.parameters(), batched.parameters(), strict=True):
        if left.grad is not None:
            torch.testing.assert_close(left.grad, right.grad, rtol=2e-3, atol=2e-5)
        else:
            assert right.grad is None


@pytest.mark.parametrize("batched", [False, True])
def test_frozen_f3_can_keep_features_on_device_for_adapter_training(tmp_path, monkeypatch, batched):
    class VgaTinyF3(TinyF3):
        w, h = 640, 480

        def forward(self, points, counts):
            return f3_batched_spatial_features(self, points, counts).permute(0, 2, 3, 1)

    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([0, 639]), "y": np.array([0, 479]),
        "t": np.array([0, 21_000]), "p": np.array([0, 1]),
    })
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model, extractor.device = VgaTinyF3().eval(), torch.device("cpu")
    extractor.model.requires_grad_(False)
    extractor.window_ms, extractor.max_windows, extractor.pool_size = 20, 2, 24
    extractor.sensor_size = (640, 480)
    extractor.preserve_aspect_ratio, extractor.center_sensor = False, False
    extractor.reverse_time, extractor.crop_sensor, extractor.pool_mode = True, True, "none"
    extractor.polarity_features, extractor.trainable, extractor.raw_features = False, False, True
    expected, expected_mask = extractor.extract(path)
    extractor.keep_features_on_device = True
    with monkeypatch.context() as context:
        def reject_cpu(self):
            raise AssertionError("features should not be copied to CPU")

        context.setattr(torch.Tensor, "cpu", reject_cpu)
        if batched:
            features, mask = extractor.extract_batch([path], 2)[0]
        else:
            features, mask = extractor.extract(path)
    torch.testing.assert_close(features, expected)
    assert torch.equal(mask, expected_mask)
    assert not torch.is_inference(features)
    adapter = torch.nn.Linear(2, 1)
    adapter(features.float()).sum().backward()
    assert adapter.weight.grad is not None
    assert all(parameter.grad is None for parameter in extractor.model.parameters())


def test_prediction_pair_has_disjoint_time_intervals_and_centered_coordinates():
    pair = make_prediction_pair(_events(), 6, 4, sensor_size=(2, 2))
    np.testing.assert_array_equal(pair.context[:, 2], np.array([1, 0.95, 0], np.float32))
    np.testing.assert_array_equal(pair.future[:, 2], [0, 0, 19])
    assert pair.context.shape == (3, 4)
    assert pair.rectangle == (2, 1, 2, 2)
    assert pair.context[0, :2] == pytest.approx([2 / 6, 1 / 4])
    target, valid = prediction_target(pair, 6, 4, torch.device("cpu"))
    assert target.shape == (1, 6, 4, 20)
    assert target.sum() == 3
    assert target[0, 2, 1, 0] == 1
    assert target[0, 3, 2, 0] == 1
    assert target[0, 2, 1, 19] == 1
    assert valid.sum() == 4
    assert not valid[0, 0, 0]


def test_prediction_pair_uses_fixed_sensor_geometry_for_sparse_events():
    pair = make_prediction_pair(_events(), 1280, 720)
    assert pair.rectangle == (320, 120, 640, 480)
    assert pair.context[0, :2] == pytest.approx([320 / 1280, 120 / 720])
    events = _events()
    events["x"][0] = 640
    with pytest.raises(ValueError, match="outside 640x480"):
        make_prediction_pair(events, 1280, 720)


def test_prediction_pair_rejects_short_clips_and_empty_future():
    events = _events()
    events["t"] = np.arange(7)
    with pytest.raises(UnusablePair, match="shorter"):
        make_prediction_pair(events, 6, 4)
    events["t"] = np.array([0, 1, 2, 3, 4, 5, 50_000])
    with pytest.raises(UnusablePair, match="empty"):
        make_prediction_pair(events, 6, 4)
    with pytest.raises(ValueError, match="exceed"):
        make_prediction_pair(_events(), 1, 1, sensor_size=(2, 2))


def test_duplicate_future_events_are_occupancy_not_counts_and_context_cap_is_deterministic():
    events = _events()
    events["x"][4], events["y"][4] = events["x"][3], events["y"][3]
    pair = make_prediction_pair(events, 6, 4, max_context_events=2, sensor_size=(2, 2))
    assert pair.context.shape == (2, 4)
    assert pair.context_count == 3
    target, _ = prediction_target(pair, 6, 4, torch.device("cpu"))
    assert target.sum() == 2
    assert np.array_equal(pair.context, make_prediction_pair(events, 6, 4, 2, (2, 2)).context)


def test_focal_loss_matches_upstream_formula_and_ignores_padding():
    torch.manual_seed(1)
    logits = torch.randn(1, 4, 4, 20, requires_grad=True)
    target = torch.zeros_like(logits)
    target[0, 1, 1, 0] = 1
    valid = torch.zeros(1, 4, 4, dtype=torch.bool)
    valid[:, 1:3, 1:3] = True
    p = logits.sigmoid()
    pt = p * target + (1 - p) * (1 - target)
    mask = valid.unsqueeze(-1).expand_as(target)
    alpha = 1 - target.sum() / mask.sum()
    expected = (F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                * (1 - pt).square() * (alpha * target + (1 - alpha) * (1 - target)) * mask).mean()
    actual = voxel_focal_loss(logits, target, valid)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad[0, 0].count_nonzero() == 0
    assert logits.grad[0, 1, 1].abs().sum() > 0


def test_adapted_checkpoint_hash_separates_cache_and_rejects_changed_weights(tmp_path):
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.device = torch.device("cpu")
    extractor.model = torch.nn.Linear(1, 1)
    extractor.model_name, extractor.window_ms = "f3", 20
    extractor.max_windows, extractor.pool_size = 5, 8
    event = tmp_path / "event.npy"
    event.touch()
    example = Example("id", "event.npy", "q", "a")
    cache = FeatureCache(extractor, tmp_path, tmp_path)
    original = cache._cache_path(example, event)
    torch.save(extractor.model.state_dict(), tmp_path / "f3.pt")
    identity = hashlib.sha256((tmp_path / "f3.pt").read_bytes()).hexdigest()
    config = {"f3_adapted": True, "f3_checkpoint_sha256": identity}
    load_finetuned_f3(extractor, config, tmp_path)
    assert cache._cache_path(example, event) != original
    with pytest.raises(ValueError, match="SHA-256"):
        load_finetuned_f3(extractor, {**config, "f3_checkpoint_sha256": "wrong"}, tmp_path)


@pytest.mark.parametrize("objective", ["predictive", "joint", "probe"])
@pytest.mark.parametrize("micro_batch_size", [1, 2])
def test_f3_only_training_exports_reloadable_weights_and_records_baseline(
    tmp_path, monkeypatch, objective, micro_batch_size,
):
    root = tmp_path / "data"
    (root / "event_npy").mkdir(parents=True)
    examples = []
    for i in range(6):
        np.save(root / "event_npy" / f"{i}.npy", _events())
        examples.append(Example(str(i), f"{i}.npy", "q", "a"))
    (tmp_path / "test.jsonl").write_text("test")
    monkeypatch.setattr(f3_pretrain, "load_eventgpt_examples", lambda path: examples)
    monkeypatch.setattr(f3_pretrain, "read_reviewed_examples", lambda *a, **k: [examples[-1]])
    monkeypatch.setattr(f3_pretrain, "select_train_validation_examples",
                        lambda *a, **k: (examples[:1], examples[3:5], 0))
    labels = tmp_path / "labels.csv"
    labels.write_text("event_data,class_id\n" + "".join(f"{i}.npy,c{i % 2}\n" for i in range(6)))

    initial = {}
    class Extractor:
        def __init__(self, *a, **k):
            assert k["preserve_aspect_ratio"] is False
            assert k["center_sensor"] is True
            self.model = TinyF3()
            initial.update(copy.deepcopy(self.model.state_dict()))

    monkeypatch.setattr(f3_pretrain, "F3FeatureExtractor", Extractor)
    monkeypatch.setattr(f3_pretrain, "DEFAULT_F3_SENSOR_SIZE", (2, 2))
    args = _build_parser().parse_args([
        "pretrain-f3", "--data-root", str(root), "--annotations", str(tmp_path / "annotations.json"),
        "--test-jsonl", str(tmp_path / "test.jsonl"), "--train-files", "3",
        "--validation-files", "2", "--epochs", "1", "--accumulation-steps", "2",
        "--micro-batch-size", str(micro_batch_size),
        "--device", "cpu", "--output-dir", str(tmp_path / "run"), "--objective", objective,
        "--class-labels", str(labels),
    ])
    f3_pretrain.run_pretraining(args)
    config = json.loads((tmp_path / "run/config.json").read_text())
    assert config["f3_sensor_size"] == [2, 2]
    metrics = [json.loads(l) for l in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in metrics] == [0, 1]
    assert metrics[0]["validation_prediction_loss"] > 0
    if objective != "predictive":
        assert metrics[1]["validation_known_class_files"] == 2
        assert metrics[1]["validation_class_balanced_top1"] is not None
    state_file = tmp_path / "run/f3.pt"
    assert config["f3_checkpoint_sha256"] == hashlib.sha256(state_file.read_bytes()).hexdigest()
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert not set(manifest["train_events"]) & set(manifest["validation_events"])
    assert "5.npy" not in manifest["train_events"]
    unchanged = all(torch.equal(value, initial[key]) for key, value in torch.load(state_file, weights_only=True).items())
    assert unchanged == (objective == "probe")
