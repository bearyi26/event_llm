import pytest
import torch
import torch.nn.functional as F
import copy
import math
import numpy as np
from types import SimpleNamespace
from transformers.tokenization_utils_base import BatchEncoding

from event_llm import baselines
from event_llm.baselines import CLIPAdapter, VoxelAdapter, load_finetuned_f3
from event_llm.models import (
    EventAdapter, F3FeatureExtractor, FeatureCache, GroundedEventAdapter, NemotronLanguageModel,
    ResamplerEventAdapter,
)
from event_llm.data import Example


def test_event_adapter_projects_features_and_masks_empty_windows() -> None:
    adapter = EventAdapter(
        feature_dim=4,
        lm_hidden_size=12,
        max_windows=2,
        pool_size=2,
        adapter_hidden_size=16,
        attention_heads=4,
        transformer_layers=1,
    )
    features = torch.randn(1, 2, 2, 2, 4)
    window_mask = torch.tensor([[True, False]])

    projected, token_mask = adapter(features, window_mask)

    assert projected.shape == (1, 8, 12)
    assert token_mask.tolist() == [[True, True, True, True, False, False, False, False]]
    assert torch.count_nonzero(projected[:, 4:]) == 0


def test_event_adapter_rejects_mismatched_window_shapes() -> None:
    adapter = EventAdapter(
        feature_dim=4,
        lm_hidden_size=12,
        max_windows=2,
        pool_size=2,
        adapter_hidden_size=16,
        attention_heads=4,
        transformer_layers=1,
    )

    with pytest.raises(ValueError, match="dimensions do not match"):
        adapter(torch.randn(1, 1, 2, 2, 4), torch.tensor([[True]]))


def test_resampler_compresses_tokens_masks_windows_and_trains() -> None:
    torch.manual_seed(7)
    adapter = ResamplerEventAdapter(
        feature_dim=4, lm_hidden_size=12, max_windows=2, pool_size=3,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1, num_queries=5,
    ).eval()
    features = torch.randn(3, 2, 3, 3, 4, requires_grad=True)
    mask = torch.tensor([[True, False], [True, True], [False, False]])
    output, output_mask = adapter(features, mask)
    assert output.shape == (3, 5, 12)
    assert output_mask.tolist() == [[True] * 5, [True] * 5, [False] * 5]
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[2]) == 0
    modified = features.detach().clone()
    modified[0, 1] = 1000
    modified[2] = 1000
    changed, _ = adapter(modified, mask)
    torch.testing.assert_close(changed[0], output[0])
    assert torch.count_nonzero(changed[2]) == 0
    output[:2].square().mean().backward()
    assert adapter.queries.grad.abs().sum() > 0
    assert adapter.cross_attention.in_proj_weight.grad.abs().sum() > 0
    assert adapter.spatial_encoder[0].weight.grad.abs().sum() > 0
    assert adapter.output_projection[1].weight.grad.abs().sum() > 0
    assert features.grad[0, 0].abs().sum() > 0
    assert torch.count_nonzero(features.grad[0, 1]) == 0
    assert torch.isfinite(features.grad).all()


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_spatial_downsample_preserves_rectangular_grid_and_masks(gradient_checkpointing) -> None:
    adapter = ResamplerEventAdapter(
        feature_dim=32, lm_hidden_size=12, max_windows=3,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_queries=5, num_event_classes=3,
        architecture="spatial_downsample", input_size=(640, 480),
        gradient_checkpointing=gradient_checkpointing,
    ).eval()
    features = torch.randn(1, 3, 640, 480, 32, requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    seen, attention_shapes = [], []
    adapter.spatial_encoder.register_forward_hook(lambda _, inputs, output: seen.append(output.shape))
    adapter.cross_attention.register_forward_pre_hook(
        lambda _, inputs: attention_shapes.append(inputs[1].shape)
    )
    out, out_mask, logits = adapter.forward_with_classification(features, mask)
    assert seen[0] == (3, 16, 20, 15)
    assert attention_shapes[0] == (1, 900, 16)
    assert adapter.spatial_embedding.shape == (1, 300, 16)
    assert out.shape == (1, 5, 12) and out_mask.all()
    assert logits.shape == (1, 3)
    (out.square().mean() + logits.square().mean()).backward()
    assert adapter.spatial_encoder[0].weight.grad.abs().sum() > 0
    assert adapter.event_classifier.weight.grad.abs().sum() > 0
    assert features.grad[0, 0].abs().sum() > 0
    assert features.grad[0, 1].abs().sum() > 0
    assert torch.count_nonzero(features.grad[0, 2]) == 0
    with pytest.raises(ValueError, match="dimensions do not match"):
        adapter(features[:, :, :480], mask)


@pytest.mark.parametrize("variant", ["latent", "projected", "grounded"])
def test_shared_classification_forward_matches_separate_eval_passes(variant) -> None:
    config = dict(
        feature_dim=4, lm_hidden_size=12, max_windows=2, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_event_classes=3,
    )
    if variant == "grounded":
        adapter = GroundedEventAdapter(**config).eval()
    else:
        adapter = ResamplerEventAdapter(**config, num_queries=3, classifier_input=variant).eval()
    features = torch.randn(2, 2, 2, 2, 4)
    mask = torch.tensor([[True, False], [False, False]])
    with torch.no_grad():
        expected, expected_mask = adapter(features, mask)
        expected_logits = adapter.classify(features, mask)
        output, output_mask, logits = adapter.forward_with_classification(features, mask)
    torch.testing.assert_close(output, expected)
    assert torch.equal(output_mask, expected_mask)
    torch.testing.assert_close(logits, expected_logits)


def test_cls_token_is_shared_with_all_language_queries_and_classifier():
    adapter = ResamplerEventAdapter(
        feature_dim=4, lm_hidden_size=12, max_windows=2, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_queries=128, num_event_classes=5, cls_token=True,
    ).eval()
    features = torch.randn(2, 2, 2, 2, 4)
    mask = torch.tensor([[True, False], [True, True]])
    query_shapes = []
    adapter.cross_attention.register_forward_pre_hook(
        lambda _, inputs: query_shapes.append(tuple(inputs[0].shape))
    )
    output, output_mask, logits = adapter.forward_with_classification(features, mask)
    assert query_shapes == [(2, 129, 16)]
    assert output.shape == (2, 128, 12)
    assert output_mask.shape == (2, 128)
    assert logits.shape == (2, 5)
    (output.square().mean() + logits.square().mean()).backward()
    assert adapter.cls_query.grad.abs().sum() > 0
    assert adapter.queries.grad.abs().sum() > 0
    assert adapter.classifier_norm.weight.grad.abs().sum() > 0
    assert adapter.event_classifier.weight.grad.abs().sum() > 0
    torch.testing.assert_close(adapter.classify(features, mask), logits.detach())


def test_fused_resampler_concatenates_masked_features_for_both_heads():
    torch.manual_seed(4)
    adapter = ResamplerEventAdapter(
        feature_dim=4, clip_feature_dim=6, lm_hidden_size=12, max_windows=2,
        pool_size=2, adapter_hidden_size=16, attention_heads=4,
        transformer_layers=1, num_queries=128, num_event_classes=1000, cls_token=True,
        clip_num_patches=3,
    ).eval()
    f3 = torch.randn(2, 2, 2, 2, 4)
    clip = torch.randn(2, 2, 3, 6)
    f3_mask = torch.tensor([[True, False], [False, False]])
    clip_mask = torch.tensor([[False, True], [False, False]])
    attention = []
    adapter.cross_attention.register_forward_pre_hook(
        lambda _, inputs: attention.append((inputs[0].shape, inputs[1].shape))
    )
    output, mask, logits = adapter.forward_with_classification((f3, clip), (f3_mask, clip_mask))
    assert attention[0] == (torch.Size([2, 129, 16]), torch.Size([2, 14, 16]))
    assert output.shape == (2, 128, 12)
    assert logits.shape == (2, 1000)
    assert mask[0].all() and not mask[1].any()
    assert torch.isfinite(output).all() and torch.count_nonzero(output[1]) == 0
    modified_f3, modified_clip = f3.clone(), clip.clone()
    modified_f3[0, 1] = 1000
    modified_clip[0, 0] = 1000
    changed, _, changed_logits = adapter.forward_with_classification(
        (modified_f3, modified_clip), (f3_mask, clip_mask),
    )
    torch.testing.assert_close(output[0], changed[0])
    torch.testing.assert_close(logits[0], changed_logits[0])
    (output[0].square().mean() + logits[0].square().mean()).backward()
    assert adapter.clip_projection.weight.grad.abs().sum() > 0
    assert adapter.spatial_encoder[0].weight.grad.abs().sum() > 0
    assert adapter.cls_query.grad.abs().sum() > 0
    assert adapter.queries.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="matching structures"):
        adapter((f3, clip), f3_mask)


def test_fused_features_reach_language_model_without_precomputed_encoding():
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm.dtype = torch.float32
    lm._use_causal_attention = lambda: None
    lm._prompt_ids = lambda question: torch.tensor([[1, 2]])
    lm.model = SimpleNamespace(get_input_embeddings=lambda: torch.nn.Embedding(3, 12))
    adapter = ResamplerEventAdapter(
        feature_dim=4, clip_feature_dim=6, lm_hidden_size=12, max_windows=1, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_queries=128, num_event_classes=1000, cls_token=True, clip_num_patches=3,
    ).eval()
    features = (torch.randn(1, 2, 2, 4), torch.randn(1, 3, 6))
    masks = (torch.tensor([True]), torch.tensor([True]))
    embeddings, mask, labels = lm._embeddings(adapter, features, masks, "question")
    assert embeddings.shape == (1, 130, 12)
    assert mask.shape == (1, 130) and mask.all()
    assert labels is None


def test_embedding_rms_accepts_paired_features_and_masks():
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm._prompt_ids = lambda question: torch.tensor([[1, 2]])
    embedding = torch.nn.Embedding(3, 12)
    lm.model = SimpleNamespace(get_input_embeddings=lambda: embedding)
    adapter = ResamplerEventAdapter(
        feature_dim=4, clip_feature_dim=6, clip_num_patches=3, lm_hidden_size=12,
        max_windows=1, pool_size=2, adapter_hidden_size=16, attention_heads=4,
        transformer_layers=1, num_queries=128,
    ).eval()
    features = (torch.randn(1, 2, 2, 4), torch.randn(1, 3, 6))
    masks = (torch.tensor([True]), torch.tensor([True]))
    event_rms, text_rms = lm.embedding_rms(adapter, features, masks, "question")
    assert event_rms > 0 and text_rms > 0


def test_fused_extractor_preserves_both_masks_and_cache_identity(tmp_path):
    class Extractor:
        window_ms, max_windows, pool_size = 20, 2, 2
        trainable = False

        def __init__(self, name, mask):
            self.model_name, self.mask, self.calls = name, mask, 0

        def extract(self, path):
            self.calls += 1
            return torch.full((2, 1), self.calls), torch.tensor(self.mask)

    f3 = Extractor("f3", [True, False])
    clip = Extractor("clip-a", [False, True])
    extractor = baselines.F3CLIPFeatureExtractor(f3, clip)
    (tmp_path / "event_npy").mkdir()
    event = tmp_path / "event_npy" / "event.npy"
    event.touch()
    example = Example("1", "event.npy", "question", "answer")
    cache = baselines.F3CLIPFeatureCache(extractor, tmp_path, tmp_path / "cache")
    features, masks = cache.get(example)
    assert masks[0].tolist() == [True, False] and masks[1].tolist() == [False, True]
    cached_features, _ = cache.get(example)
    assert torch.equal(features[1], cached_features[1])
    assert (f3.calls, clip.calls) == (2, 1)
    other_clip = Extractor("clip-b", [True, True])
    other = baselines.F3CLIPFeatureCache(
        baselines.F3CLIPFeatureExtractor(f3, other_clip), tmp_path, tmp_path / "cache",
    )
    _, other_masks = other.get(example)
    assert other_masks[1].tolist() == [True, True]
    assert (f3.calls, other_clip.calls) == (3, 1)


def test_clip_batched_extraction_matches_individual_windows():
    extractor = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    extractor.device, extractor.dtype, extractor.max_windows = torch.device("cpu"), torch.float32, 3

    class Model:
        def __init__(self):
            self.sizes = []

        def __call__(self, pixel_values):
            self.sizes.append(len(pixel_values))
            values = pixel_values.flatten(1).mean(dim=1)
            tokens = torch.stack((values, values + 1, values + 2), dim=1).unsqueeze(-1)
            return SimpleNamespace(last_hidden_state=tokens)

    extractor.model = Model()
    prepared = [
        (torch.tensor([[[[1.0]]], [[[2.0]]]]), torch.tensor([True, False, True])),
        (torch.tensor([[[[3.0]]]]), torch.tensor([False, True, False])),
    ]
    expected = [extractor.extract_prepared_batch([item])[0] for item in prepared]
    actual = extractor.extract_prepared_batch(prepared)
    assert extractor.model.sizes == [2, 1, 3]
    for (features, mask), (expected_features, expected_mask) in zip(actual, expected, strict=True):
        torch.testing.assert_close(features, expected_features)
        assert torch.equal(mask, expected_mask)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
)])
def test_clip_real_preprocessing_and_batched_encoder_match_sequential(tmp_path, device):
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

    extractor = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    extractor.device, extractor.dtype = torch.device("cuda:0" if device == "cuda" else device), torch.float32
    extractor.window_ms, extractor.max_windows = 20, 3
    extractor.processor = CLIPImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32},
    )
    extractor.model = CLIPVisionModel(CLIPVisionConfig(
        image_size=32, patch_size=16, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=4,
    )).to(device).eval()
    paths = [tmp_path / "a.npy", tmp_path / "b.npy"]
    for path, times in zip(paths, ([0, 1000, 41000], [0, 1000]), strict=True):
        np.save(path, {
            "x": np.array([3, 5, 6][:len(times)]),
            "y": np.array([7, 9, 10][:len(times)]),
            "t": np.array(times),
            "p": np.array([0, 1, 0][:len(times)]),
        })
    prepared = [extractor.prepare(path) for path in paths]
    assert prepared[0][1].tolist() == [True, False, True]
    assert prepared[1][1].tolist() == [True, False, False]
    sequential = [extractor.extract(path) for path in paths]
    batched = extractor.extract_prepared_batch(prepared)
    for (features, mask), (expected, expected_mask) in zip(batched, sequential, strict=True):
        assert features.device == extractor.device and mask.device == extractor.device
        torch.testing.assert_close(features, expected, rtol=2e-3, atol=2e-3)
        assert torch.equal(mask, expected_mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_clip_cache_keeps_live_features_on_gpu_and_disk_payload_on_cpu(tmp_path):
    extractor = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    extractor.device, extractor.dtype = torch.device("cuda:0"), torch.float32
    extractor.model_name, extractor.window_ms = "clip-device-test", 20
    extractor.max_windows, extractor.pool_size = 2, 2
    extractor.prepare = lambda path: (torch.ones(1, 1, 1, 1), torch.tensor([True, False]))
    extractor.model = lambda pixel_values: SimpleNamespace(
        last_hidden_state=torch.ones(1, 4, 2, device=extractor.device),
    )
    (tmp_path / "event_npy").mkdir()
    (tmp_path / "event_npy" / "event.npy").touch()
    example = Example("0", "event.npy", "q", "a")
    cache = baselines.CLIPFeatureCache(extractor, tmp_path, tmp_path / "cache")
    fresh = cache.get(example)
    with cache.prefetch([example], workers=1):
        cached = cache.get(example)
    assert all(tensor.device == extractor.device for tensor in (*fresh, *cached))
    torch.testing.assert_close(fresh[0], cached[0])
    payload = torch.load(next((tmp_path / "cache").glob("*.pt")), weights_only=True)
    assert payload["features"].device.type == payload["window_mask"].device.type == "cpu"


def test_clip_cache_prefetch_batches_misses_preserves_order_and_reuses_cache(tmp_path):
    import threading

    extractor = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    extractor.model_name, extractor.window_ms = "clip-test", 20
    extractor.max_windows, extractor.pool_size, extractor.cache_pool_size = 1, 8, 0
    main_thread = threading.get_ident()
    ready = threading.Event()
    calls = []
    batches = []

    def prepare(path):
        assert threading.get_ident() != main_thread
        calls.append(path.name)
        if path.name == "1.npy":
            ready.set()
        return torch.tensor([[int(path.stem)]]), torch.tensor([True])

    def extract_batch(prepared):
        assert threading.get_ident() == main_thread
        batches.append(len(prepared))
        return [(pixels.float(), mask) for pixels, mask in prepared]

    extractor.prepare = prepare
    extractor.extract_prepared_batch = extract_batch
    (tmp_path / "event_npy").mkdir()
    for i in range(3):
        (tmp_path / "event_npy" / f"{i}.npy").touch()
    examples = [Example(str(i), f"{i}.npy", "q", "a") for i in (0, 1, 0, 2)]
    cache = baselines.CLIPFeatureCache(extractor, tmp_path, tmp_path / "cache")
    with cache.prefetch(examples, workers=2):
        assert ready.wait(timeout=5)
        values = cache.get_many(examples[:3]) + cache.get_many(examples[3:])
    assert [features.item() for features, _ in values] == [0, 1, 0, 2]
    assert batches == [2, 1]
    assert cache._clip_pending is None

    calls.clear()
    with cache.prefetch(examples, workers=2):
        cached = cache.get_many(examples)
    assert not calls and batches == [2, 1]
    assert [features.item() for features, _ in cached] == [0, 1, 0, 2]
    (tmp_path / "event_npy" / "3.npy").touch()
    mixed = [examples[0], Example("3", "3.npy", "q", "a")]
    with cache.prefetch(mixed, workers=2):
        values = cache.get_many(mixed)
    assert [features.item() for features, _ in values] == [0, 3]
    assert calls == ["3.npy"] and batches == [2, 1, 1]


def test_clip_prefetch_propagates_errors_and_validates_order(tmp_path):
    extractor = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    extractor.model_name, extractor.window_ms = "clip-test", 20
    extractor.max_windows, extractor.pool_size, extractor.cache_pool_size = 1, 8, 0
    (tmp_path / "event_npy").mkdir()
    for name in ("bad.npy", "other.npy"):
        (tmp_path / "event_npy" / name).touch()
    bad = Example("bad", "bad.npy", "q", "a")
    other = Example("other", "other.npy", "q", "a")

    def fail(path):
        raise ValueError(f"Bad event file: {path.name}")

    extractor.prepare = fail
    cache = baselines.CLIPFeatureCache(extractor, tmp_path, tmp_path / "cache")
    with pytest.raises(ValueError, match="Bad event file"):
        with cache.prefetch([bad], workers=1):
            cache.get(bad)
    assert cache._clip_pending is None
    with pytest.raises(RuntimeError, match="prefetch order mismatch"):
        with cache.prefetch([bad], workers=1):
            cache.get(other)
    assert cache._clip_pending is None


def test_clip_cache_batches_without_cache_or_workers(tmp_path):
    extractor = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    extractor.model_name, extractor.window_ms = "clip-test", 20
    extractor.max_windows, extractor.pool_size = 1, 8
    calls = []
    extractor.prepare = lambda path: (torch.tensor([[int(path.stem)]]), torch.tensor([True]))

    def encode(items):
        calls.append(len(items))
        return [(pixels.float(), mask) for pixels, mask in items]

    extractor.extract_prepared_batch = encode
    (tmp_path / "event_npy").mkdir()
    examples = [Example(str(i), f"{i}.npy", "q", "a") for i in range(2)]
    for example in examples:
        (tmp_path / "event_npy" / example.event_data).touch()
    cache = baselines.CLIPFeatureCache(extractor, tmp_path, tmp_path / "cache", enabled=False)
    with cache.prefetch(examples, workers=0):
        first = cache.get_many(examples)
    second = cache.get_many(examples)
    assert calls == [2, 2]
    assert [features.item() for features, _ in first] == [0, 1]
    assert [features.item() for features, _ in second] == [0, 1]
    assert not (tmp_path / "cache").exists()


def test_fusion_prefetch_keeps_f3_and_clip_aligned_across_batches(tmp_path):
    f3 = F3FeatureExtractor.__new__(F3FeatureExtractor)
    f3.model_name, f3.window_ms, f3.max_windows, f3.pool_size = "f3-test", 20, 1, 1
    f3.trainable = False
    f3._prepare_windows = lambda path: [
        (0, np.array([[int(path.stem)]], dtype=np.float32), None),
    ]
    f3.extract_prepared = lambda windows: (
        torch.from_numpy(windows[0][1]), torch.tensor([True]),
    )
    clip = baselines.CLIPFeatureExtractor.__new__(baselines.CLIPFeatureExtractor)
    clip.model_name, clip.window_ms, clip.max_windows = "clip-test", 20, 1
    clip.pool_size, clip.cache_pool_size = 1, 0
    clip.prepare = lambda path: (torch.tensor([[int(path.stem)]]), torch.tensor([True]))
    clip.extract_prepared_batch = lambda items: [(pixels.float(), mask) for pixels, mask in items]
    (tmp_path / "event_npy").mkdir()
    examples = [Example(str(i), f"{i}.npy", "q", "a") for i in range(5)]
    for example in examples:
        (tmp_path / "event_npy" / example.event_data).touch()
    cache = baselines.F3CLIPFeatureCache(
        baselines.F3CLIPFeatureExtractor(f3, clip), tmp_path, tmp_path / "cache",
    )
    with cache.prefetch(iter(examples), workers=2):
        outputs = cache.get_many(examples[:3]) + cache.get_many(examples[3:])
    for i, ((f3_features, clip_features), (f3_mask, clip_mask)) in enumerate(outputs):
        assert f3_features.item() == clip_features.item() == i
        assert f3_mask.tolist() == clip_mask.tolist() == [True]


@pytest.mark.parametrize(("backend", "token_count"), [("f3", 900), ("clip", 147), ("f3-clip", 1047)])
def test_comparison_resampler_shapes_masks_and_gradient_flow(backend, token_count):
    config = dict(
        backend=backend, adapter_variant="resampler", feature_dim=4 if backend != "clip" else 6,
        clip_feature_dim=6 if backend == "f3-clip" else 0, clip_num_patches=49,
        lm_hidden_size=12, max_windows=3, pool_size=24, adapter_hidden_size=16,
        attention_heads=4, transformer_layers=1, resampler_architecture="spatial_downsample",
        f3_input_size=[640, 480], resampler_queries=128,
    )
    adapter = baselines.build_adapter(config).eval()
    f3 = torch.randn(1, 3, 640, 480, 4)
    clip = torch.randn(1, 3, 49, 6)
    mask = torch.tensor([[True, False, True]])
    features = (f3, clip) if backend == "f3-clip" else f3 if backend == "f3" else clip
    masks = (mask, mask) if backend == "f3-clip" else mask
    seen = []
    def observe(_, inputs, kwargs):
        seen.append((inputs[0].shape, inputs[1].shape, kwargs["key_padding_mask"].clone()))
    adapter.cross_attention.register_forward_pre_hook(observe, with_kwargs=True)
    output, output_mask = adapter(features, masks)
    assert output.shape == (1, 128, 12) and output_mask.all()
    assert seen[0][0] == (1, 128, 16) and seen[0][1] == (1, token_count, 16)
    expected_mask = []
    if backend != "clip":
        expected_mask.extend([False] * 300 + [True] * 300 + [False] * 300)
    if backend != "f3":
        expected_mask.extend([False] * 49 + [True] * 49 + [False] * 49)
    assert seen[0][2].tolist() == [expected_mask]
    output.square().mean().backward()
    assert adapter.queries.grad.abs().sum() > 0
    assert adapter.cross_attention.in_proj_weight.grad.abs().sum() > 0
    assert adapter.output_projection[-1].weight.grad.abs().sum() > 0
    if backend != "clip":
        assert adapter.spatial_encoder[3].stride == (4, 4)
        assert adapter.spatial_encoder[0].weight.grad.abs().sum() > 0
        assert adapter.f3_norm.weight.grad.abs().sum() > 0
    if backend != "f3":
        assert adapter.clip_projection.weight.grad.abs().sum() > 0
        assert adapter.clip_norm.weight.grad.abs().sum() > 0


def test_fused_context_matches_independent_branches_with_shared_weights():
    common = dict(
        adapter_variant="resampler", lm_hidden_size=12, max_windows=1, pool_size=24,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        resampler_architecture="spatial_downsample", f3_input_size=[640, 480],
        resampler_queries=128, clip_num_patches=49,
    )
    f3_adapter = baselines.build_adapter({**common, "backend": "f3", "feature_dim": 4}).eval()
    clip_adapter = baselines.build_adapter({**common, "backend": "clip", "feature_dim": 6}).eval()
    fused = baselines.build_adapter({
        **common, "backend": "f3-clip", "feature_dim": 4, "clip_feature_dim": 6,
    }).eval()
    fused.load_state_dict(f3_adapter.state_dict(), strict=False)
    fused.load_state_dict(
        {key: value for key, value in clip_adapter.state_dict().items() if key.startswith("clip_")},
        strict=False,
    )
    contexts = []
    for adapter in (f3_adapter, clip_adapter, fused):
        adapter.cross_attention.register_forward_pre_hook(
            lambda _, inputs: contexts.append(inputs[1].detach().clone())
        )
    f3 = torch.randn(1, 1, 640, 480, 4)
    clip = torch.randn(1, 1, 49, 6)
    mask = torch.tensor([[True]])
    with torch.no_grad():
        f3_adapter(f3, mask)
        clip_adapter(clip, mask)
        fused((f3, clip), (mask, mask))
    torch.testing.assert_close(contexts[0], contexts[2][:, :300])
    torch.testing.assert_close(contexts[1], contexts[2][:, 300:])


def test_clip_uses_matching_time_windows_and_excludes_cls(tmp_path, monkeypatch):
    from transformers import CLIPImageProcessor, CLIPVisionModel
    from event_llm.data import load_event_stream, make_event_windows

    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([3, 4, 5]), "y": np.array([63, 8, 9]),
        "t": np.array([0, 20000, 40000]), "p": np.array([0, 1, 0]),
    })
    images_seen = []

    class Processor:
        def __call__(self, *, images, return_tensors):
            images_seen.extend(images)
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, *, pixel_values):
            values = torch.arange(50, dtype=torch.float32)[None, :, None]
            return SimpleNamespace(last_hidden_state=values.expand(len(pixel_values), 50, 4))

    vision = Vision()
    monkeypatch.setattr(CLIPImageProcessor, "from_pretrained", lambda *args, **kwargs: Processor())
    monkeypatch.setattr(CLIPVisionModel, "from_pretrained", lambda *args, **kwargs: vision)
    extractor = baselines.CLIPFeatureExtractor(torch.device("cpu"), "test", 20, 3, 24)
    features, mask = extractor.extract(path)
    expected = make_event_windows(load_event_stream(path), 20, 3, sensor_size=(640, 480))
    assert mask.tolist() == [window.has_events for window in expected] == [True, True, True]
    assert features.shape == (3, 49, 4) and features[0, 0, 0] == 1
    assert all(image.shape == (480, 640, 3) for image in images_seen)
    assert images_seen[0][63, 3].tolist() == [0, 0, 255]
    assert images_seen[1][8, 4].tolist() == [255, 0, 0]
    assert images_seen[2][9, 5].tolist() == [0, 0, 255]
    assert not vision.training and not vision.weight.requires_grad


def test_cls_token_can_be_sent_to_lm_without_projecting_during_classification():
    adapter = ResamplerEventAdapter(
        feature_dim=4, lm_hidden_size=12, max_windows=2, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
        num_queries=128, num_event_classes=5, cls_token=True, cls_to_lm=True,
    ).eval()
    features = torch.randn(2, 2, 2, 2, 4)
    mask = torch.tensor([[True, False], [False, False]])
    projected = []
    adapter.output_projection.register_forward_hook(lambda *args: projected.append(True))
    logits = adapter.classify(features, mask)
    assert not projected
    logits.sum().backward()
    assert adapter.cls_query.grad.abs().sum() > 0
    assert adapter.queries.grad.abs().sum() > 0
    assert all(p.grad is None for p in adapter.output_projection.parameters())
    adapter.zero_grad(set_to_none=True)
    language_output, _ = adapter(features, mask)
    language_output[:, 0].square().sum().backward()
    assert adapter.cls_query.grad.abs().sum() > 0
    with torch.no_grad():
        latent, _ = adapter._encode(features, mask)
        output, output_mask, joint_logits = adapter.forward_with_classification(features, mask)
        separate_output, separate_mask = adapter(features, mask)
    assert output.shape == (2, 129, 12)
    assert output_mask.tolist() == [[True] * 129, [False] * 129]
    torch.testing.assert_close(output, separate_output)
    torch.testing.assert_close(output[0, 0], adapter.output_projection(latent)[0, 0])
    assert torch.equal(output_mask, separate_mask)
    torch.testing.assert_close(logits, joint_logits)
    with pytest.raises(ValueError, match="requires cls_token"):
        ResamplerEventAdapter(4, 12, cls_to_lm=True)


def test_resampler_factory_restores_query_count() -> None:
    config = dict(
        backend="f3", adapter_variant="resampler", feature_dim=4, lm_hidden_size=12,
        max_windows=2, pool_size=3, adapter_hidden_size=16, attention_heads=4,
        transformer_layers=1, resampler_queries=7,
    )
    adapter = baselines.build_adapter(config)
    output, mask = adapter(torch.randn(1, 2, 3, 3, 4), torch.ones(1, 2, dtype=torch.bool))
    assert output.shape == (1, 7, 12)
    assert mask.all()
    restored = baselines.build_adapter(config)
    restored.load_state_dict(adapter.state_dict(), strict=True)
    assert adapter.architecture == "legacy"
    with pytest.raises(ValueError, match="num_queries"):
        baselines.build_adapter({**config, "resampler_queries": 0})


def test_resampler_factory_restores_cls_query_configuration():
    config = dict(
        backend="f3", adapter_variant="resampler", feature_dim=4, lm_hidden_size=12,
        max_windows=2, pool_size=3, adapter_hidden_size=16, attention_heads=4,
        transformer_layers=1, resampler_queries=7, resampler_cls_token=True,
        resampler_architecture="legacy", event_class_names=["n00000001", "n00000002"],
    )
    adapter = baselines.build_adapter(config)
    assert adapter.cls_token and adapter.cls_query.shape == (1, 1, 16)
    restored = baselines.build_adapter(config)
    restored.load_state_dict(adapter.state_dict(), strict=True)


def test_embedding_rms_excludes_masked_event_tokens() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    embedding = torch.nn.Embedding(2, 2)
    with torch.no_grad():
        embedding.weight.fill_(4)
    lm.model = SimpleNamespace(get_input_embeddings=lambda: embedding)
    lm._prompt_ids = lambda question: torch.tensor([[0, 1]])

    class Adapter(torch.nn.Module):
        def forward(self, features, mask):
            return torch.tensor([[[2., 2.], [100., 100.]]]), torch.tensor([[True, False]])

    event_rms, text_rms = lm.embedding_rms(
        Adapter(), torch.zeros(1, 1), torch.tensor([True]), "question"
    )
    assert event_rms == pytest.approx(2)
    assert text_rms == pytest.approx(4)


def test_default_resampler_accepts_24_grid_and_outputs_128_tokens() -> None:
    adapter = ResamplerEventAdapter(
        feature_dim=4, lm_hidden_size=12, adapter_hidden_size=8,
        attention_heads=2, transformer_layers=1,
    )
    output, mask = adapter(torch.randn(1, 5, 24, 24, 4), torch.ones(1, 5, dtype=torch.bool))
    assert output.shape == (1, 128, 12)
    assert mask.all()


def test_grounded_adapter_starts_as_standard_and_learns_visual_skip() -> None:
    config = dict(feature_dim=4, lm_hidden_size=12, max_windows=2, pool_size=2,
                  adapter_hidden_size=16, attention_heads=4, transformer_layers=1)
    original = EventAdapter(**config).eval()
    grounded = GroundedEventAdapter(**config).eval()
    missing, unexpected = grounded.load_state_dict(original.state_dict(), strict=False)
    assert missing == ["visual_skip.weight"]
    assert not unexpected
    features = torch.randn(1, 2, 2, 2, 4)
    mask = torch.tensor([[True, False]])
    expected, expected_mask = original(features, mask)
    actual, actual_mask = grounded(features, mask)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_mask, expected_mask)
    actual.sum().backward()
    assert grounded.visual_skip.weight.grad.abs().sum() > 0
    with torch.no_grad():
        grounded.visual_skip.weight.fill_(0.1)
    assert torch.count_nonzero(grounded(features, mask)[0][:, 4:]) == 0


def test_f3_loads_compiled_checkpoint_and_uses_clamped_single_window_mode(monkeypatch) -> None:
    original = torch.nn.Linear(1, 1)
    original.multi_hash_encoder = torch.nn.Module()
    original.multi_hash_encoder.resolutions = torch.ones(1)

    def load(*args, **kwargs):
        assert kwargs["pretrained"] is True
        assert kwargs["compile"] is True
        assert kwargs["single_batch_mode"] is True
        return torch.compile(original)

    monkeypatch.setattr(torch.hub, "load", load)
    extractor = F3FeatureExtractor(torch.device("cpu"), model_name="1280x720x20_patchff_ds1_small", raw_features=False)
    assert extractor.model is original
    assert extractor.preserve_aspect_ratio is True
    assert extractor.reverse_time is True
    assert extractor.crop_sensor is True
    assert extractor.pool_mode == "avgmax"
    assert extractor.pool_size == 24
    assert not original.weight.requires_grad
    centered = F3FeatureExtractor(torch.device("cpu"), model_name="1280x720x20_patchff_ds1_small", center_sensor=True, raw_features=False)
    assert centered.preserve_aspect_ratio is False


def test_vga_f3_loads_official_weights_and_preserves_native_coordinates(tmp_path, monkeypatch) -> None:
    class Model(torch.nn.Module):
        w, h = 640, 480

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.multi_hash_encoder = torch.nn.Module()
            self.multi_hash_encoder.resolutions = torch.ones(1)

        def forward(self, points, counts):
            self.points = points.clone()
            return torch.ones(1, 2, 2, 1)

    original = Model()
    compiled = torch.compile(original)

    def load(*args, **kwargs):
        assert kwargs["name"] == "640x480x20_patchff_ds1_small"
        assert kwargs["pretrained"] is False
        return compiled

    def load_weights(url, **kwargs):
        assert url.endswith("/patchff_fulldsec_small_20ms.pth")
        return {"model": {"_orig_mod.weight": torch.tensor([3.0])}}

    monkeypatch.setattr(torch.hub, "load", load)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", load_weights)
    extractor = F3FeatureExtractor(torch.device("cpu"), max_windows=1, pool_size=2)
    assert extractor.model.weight.item() == 3.0
    assert not extractor.preserve_aspect_ratio
    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([0, 100, 639]), "y": np.array([0, 200, 479]),
        "t": np.array([0, 1000, 2000]), "p": np.array([0, 1, 0]),
    })
    windows = extractor._prepare_windows(path)
    np.testing.assert_allclose(
        windows[0][1][:, :2], [[0, 0], [100 / 640, 200 / 480], [639 / 640, 479 / 480]],
    )
    assert windows[0][2] == (0.0, 0.0, 1.0, 1.0)
    extractor.sensor_size = (320, 240)
    np.save(path, {
        "x": np.array([100]), "y": np.array([200]),
        "t": np.array([0]), "p": np.array([0]),
    })
    with pytest.raises(ValueError, match="requires a 640x480 sensor"):
        extractor._prepare_windows(path)


def test_f3_aspect_and_polarity_features_preserve_orientation(tmp_path) -> None:
    class Model:
        w, h = 8, 4

        def __call__(self, points, counts):
            self.points = points.clone()
            return None, torch.ones(1, self.w, self.h, 2)

    event_file = tmp_path / "event.npy"
    events = {
        "x": np.array([0, 3]), "y": np.array([0, 3]),
        "t": np.array([0, 10_000]), "p": np.array([0, 1]),
    }
    np.save(event_file, events)
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model = Model()
    extractor.device = torch.device("cpu")
    extractor.window_ms, extractor.max_windows, extractor.pool_size = 20, 2, 4
    extractor.preserve_aspect_ratio, extractor.polarity_features = True, True
    extractor.reverse_time = False
    features, mask = extractor.extract(event_file)
    assert mask.tolist() == [True, False]
    assert features.shape == (2, 4, 4, 4)
    assert extractor.model.points[:, 0].tolist() == pytest.approx([0.25, 0.625])
    assert extractor.model.points[:, 1].tolist() == pytest.approx([0, 0.75])
    assert features[0, 1, 0, 2] > 0
    assert features[0, 2, 3, 3] > 0
    events["p"] = 1 - events["p"]
    np.save(event_file, events)
    flipped, _ = extractor.extract(event_file)
    assert torch.equal(features[..., :2], flipped[..., :2])
    assert torch.equal(features[..., 2], flipped[..., 3])
    assert torch.equal(features[..., 3], flipped[..., 2])


def test_f3_sensor_crop_avgmax_and_polarity_grids_align(tmp_path) -> None:
    class Model:
        w, h = 8, 4

        def __call__(self, points, counts):
            return torch.arange(32, dtype=torch.float32).reshape(1, 8, 4, 1)

    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([0, 3]), "y": np.array([0, 3]),
        "t": np.array([0, 1000]), "p": np.array([0, 1]),
    })
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model = Model()
    extractor.device = torch.device("cpu")
    extractor.window_ms, extractor.max_windows, extractor.pool_size = 20, 1, 2
    extractor.sensor_size = (4, 4)
    extractor.preserve_aspect_ratio, extractor.polarity_features = True, True
    extractor.reverse_time, extractor.center_sensor = True, False
    extractor.crop_sensor, extractor.pool_mode = True, "avgmax"
    features, mask = extractor.extract(path)
    assert mask.tolist() == [True]
    torch.testing.assert_close(features[0, :, :, 0].float(), torch.tensor([[10.5, 12.5], [18.5, 20.5]]))
    torch.testing.assert_close(features[0, :, :, 1].float(), torch.tensor([[13., 15.], [21., 23.]]))
    assert features[0, 0, 0, 2] > 0
    assert features[0, 1, 1, 3] > 0
    assert features[..., 2:].count_nonzero() == 2


def test_f3_sensor_crop_scales_to_downsampled_feature_map(tmp_path) -> None:
    class Model:
        w, h = 8, 4

        def __call__(self, points, counts):
            return torch.arange(8, dtype=torch.float32).reshape(1, 4, 2, 1)

    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([0, 3]), "y": np.array([0, 1]),
        "t": np.array([0, 1000]), "p": np.array([0, 1]),
    })
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model = Model()
    extractor.device = torch.device("cpu")
    extractor.window_ms, extractor.max_windows, extractor.pool_size = 20, 1, 2
    extractor.sensor_size = (4, 2)
    extractor.preserve_aspect_ratio, extractor.polarity_features = False, True
    extractor.reverse_time, extractor.center_sensor = True, True
    extractor.crop_sensor, extractor.pool_mode = True, "avg"
    features, _ = extractor.extract(path)
    torch.testing.assert_close(features[0, :, :, 0].float(), torch.tensor([[2., 3.], [4., 5.]]))
    assert features[0, 0, 0, 1] > 0
    assert features[0, 1, 1, 2] > 0


def test_f3_reverse_time_reaches_model(tmp_path, monkeypatch) -> None:
    class Model(torch.nn.Module):
        w, h = 2, 2

        def __init__(self):
            super().__init__()
            self.multi_hash_encoder = torch.nn.Module()
            self.multi_hash_encoder.resolutions = torch.ones(1)

        def forward(self, points, counts):
            self.points = points.clone()
            return torch.ones(1, 2, 2, 1)

    event_file = tmp_path / "event.npy"
    np.save(event_file, {
        "x": np.array([0, 0, 0, 0, 1, 1]), "y": np.array([0, 0, 0, 0, 1, 1]),
        "t": np.array([0, 1, 999, 1000, 19_000, 19_999]), "p": np.array([0, 1, 0, 1, 0, 1]),
    })
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: SimpleNamespace(_orig_mod=Model()))
    extractor = F3FeatureExtractor(torch.device("cpu"), model_name="1280x720x20_patchff_ds1_small", max_windows=1, pool_size=2, raw_features=False)
    extractor.extract(event_file)
    assert extractor.model.points[:, 2].tolist() == pytest.approx([1.0, 0.95, 0.95, 0.95, 0.05, 0.0])


@pytest.mark.parametrize(
    ("source_size", "field_size", "expected"),
    [
        ((640, 480), (1280, 720), [[160 / 1280, 0], [(160 + 639 * 1.5) / 1280, 479 * 1.5 / 720]]),
        ((8, 2), (8, 4), [[0, 1 / 4], [7 / 8, 2 / 4]]),
    ],
)
def test_default_f3_resize_uses_same_scale_on_both_axes(
    tmp_path, monkeypatch, source_size, field_size, expected,
) -> None:
    class Model(torch.nn.Module):
        w, h = field_size

        def __init__(self):
            super().__init__()
            self.multi_hash_encoder = torch.nn.Module()
            self.multi_hash_encoder.resolutions = torch.ones(1)

        def forward(self, points, counts):
            self.points = points.clone()
            return torch.ones(1, 2, 2, 1)

    path = tmp_path / "events.npy"
    np.save(path, {
        "x": np.array([0, source_size[0] - 1]), "y": np.array([0, source_size[1] - 1]),
        "t": np.array([0, 1000]), "p": np.array([0, 1]),
    })
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: SimpleNamespace(_orig_mod=Model()))
    extractor = F3FeatureExtractor(
        torch.device("cpu"), model_name="1280x720x20_patchff_ds1_small",
        max_windows=1, pool_size=2, sensor_size=source_size, raw_features=False,
    )
    extractor.extract(path)
    np.testing.assert_allclose(extractor.model.points[:, :2].numpy(), expected, atol=1e-6)


def test_fixed_sensor_size_keeps_sparse_clip_coordinates_and_checks_bounds(tmp_path, monkeypatch) -> None:
    class Model(torch.nn.Module):
        w, h = 1280, 720

        def __init__(self):
            super().__init__()
            self.multi_hash_encoder = torch.nn.Module()
            self.multi_hash_encoder.resolutions = torch.ones(1)

        def forward(self, points, counts):
            self.points = points.clone()
            return torch.ones(1, 2, 2, 1)

    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: SimpleNamespace(_orig_mod=Model()))
    extractor = F3FeatureExtractor(torch.device("cpu"), model_name="1280x720x20_patchff_ds1_small", max_windows=1, pool_size=2, raw_features=False)
    path = tmp_path / "events.npy"
    events = {
        "x": np.array([100, 639]), "y": np.array([100, 479]),
        "t": np.array([0, 1000]), "p": np.array([0, 1]),
    }
    np.save(path, events)
    extractor.extract(path)
    full_point = extractor.model.points[0, :2].clone()
    events["x"][1], events["y"][1] = 300, 200
    np.save(path, events)
    extractor.extract(path)
    torch.testing.assert_close(extractor.model.points[0, :2], full_point)
    torch.testing.assert_close(full_point, torch.tensor([(160 + 150) / 1280, 150 / 720]))
    events["x"][1] = 640
    np.save(path, events)
    with pytest.raises(ValueError, match="outside 640x480"):
        extractor.extract(path)
    events["x"][1], events["y"][1] = 300, 480
    np.save(path, events)
    with pytest.raises(ValueError, match="outside 640x480"):
        extractor.extract(path)


def test_f3_sensor_centering_preserves_pixel_scale(tmp_path) -> None:
    class Model:
        w, h = 8, 4

        def __call__(self, points, counts):
            self.points = points.clone()
            return torch.ones(1, 8, 4, 1)

    path = tmp_path / "events.npy"
    np.save(path, {"x": np.array([0, 3]), "y": np.array([0, 1]),
                   "t": np.array([0, 1000]), "p": np.array([0, 1])})
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.device = torch.device("cpu")
    extractor.model = Model()
    extractor.window_ms, extractor.max_windows, extractor.pool_size = 20, 1, 2
    extractor.reverse_time, extractor.center_sensor = True, True
    extractor.preserve_aspect_ratio, extractor.polarity_features = False, False
    extractor.extract(path)
    assert extractor.model.points[:, 0].tolist() == pytest.approx([2 / 8, 5 / 8])
    assert extractor.model.points[:, 1].tolist() == pytest.approx([1 / 4, 2 / 4])


def test_f3_checkpoint_config_restores_time_convention(monkeypatch) -> None:
    def fake_extractor(*args, **kwargs):
        return kwargs["reverse_time"]

    monkeypatch.setattr(baselines, "F3FeatureExtractor", fake_extractor)
    config = {"backend": "f3", "f3_model": "f3", "window_ms": 20, "max_windows": 5, "pool_size": 8}
    assert baselines.build_extractor(config, torch.device("cpu")) is False
    assert baselines.build_extractor({**config, "f3_reverse_time": True}, torch.device("cpu")) is True


def test_f3_feature_cache_separates_preprocessing_options(tmp_path) -> None:
    file = tmp_path / "event.npy"
    file.touch()
    example = Example("id", "event.npy", "q", "a")
    base = dict(model_name="f3", window_ms=20, max_windows=5, pool_size=8)
    paths = [
        FeatureCache(SimpleNamespace(**base, preserve_aspect_ratio=a, polarity_features=p, reverse_time=r), tmp_path, tmp_path)
        ._cache_path(example, file)
        for a, p, r in (
            (False, False, False), (True, False, False),
            (False, True, False), (True, True, False), (False, False, True),
        )
    ]
    assert len(set(paths)) == 5
    assert paths[0] == FeatureCache(SimpleNamespace(**base), tmp_path, tmp_path)._cache_path(example, file)
    fixed = FeatureCache(SimpleNamespace(**base, sensor_size=(640, 480)), tmp_path, tmp_path)
    assert fixed._cache_path(example, file) != paths[0]
    cropped = FeatureCache(SimpleNamespace(**base, crop_sensor=True), tmp_path, tmp_path)
    avgmax = FeatureCache(SimpleNamespace(**base, pool_mode="avgmax"), tmp_path, tmp_path)
    assert len({paths[0], cropped._cache_path(example, file), avgmax._cache_path(example, file)}) == 3


@pytest.mark.parametrize("crop_sensor,pool_mode,expected_grad", [(False, "avg", 4), (True, "avgmax", 8)])
def test_trainable_f3_features_preserve_gradients_and_cannot_be_cached(
    tmp_path, crop_sensor, pool_mode, expected_grad,
) -> None:
    class Model(torch.nn.Module):
        w, h = 2, 2

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, points, counts):
            return None, self.scale * torch.ones(1, 2, 2, 1)

    event_file = tmp_path / "event.npy"
    np.save(event_file, {
        "x": np.array([0, 1]), "y": np.array([0, 1]),
        "t": np.array([0, 1000]), "p": np.array([0, 1]),
    })
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.model = Model()
    extractor.device = torch.device("cpu")
    extractor.window_ms, extractor.max_windows, extractor.pool_size = 20, 2, 2
    extractor.preserve_aspect_ratio, extractor.polarity_features = False, False
    extractor.reverse_time = False
    extractor.trainable = True
    extractor.crop_sensor, extractor.pool_mode = crop_sensor, pool_mode
    features, mask = extractor.extract(event_file)
    assert mask.tolist() == [True, False]
    features.sum().backward()
    assert extractor.model.scale.grad.item() == pytest.approx(expected_grad)
    with pytest.raises(ValueError, match="caching"):
        FeatureCache(extractor, tmp_path, tmp_path, enabled=True)


def test_finetuned_f3_checkpoint_restores_weights_and_requires_file(tmp_path) -> None:
    extractor = F3FeatureExtractor.__new__(F3FeatureExtractor)
    extractor.device = torch.device("cpu")
    extractor.model = torch.nn.Linear(1, 1)
    expected = {"weight": torch.tensor([[2.0]]), "bias": torch.tensor([3.0])}
    torch.save(expected, tmp_path / "f3.pt")
    load_finetuned_f3(extractor, {"f3_finetuned": True}, tmp_path)
    assert torch.equal(extractor.model.weight, expected["weight"])
    assert torch.equal(extractor.model.bias, expected["bias"])
    with pytest.raises(FileNotFoundError):
        load_finetuned_f3(extractor, {"f3_finetuned": True}, tmp_path / "missing")


def test_prompt_accepts_transformers_batch_encoding() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return BatchEncoding({"input_ids": torch.tensor([[1, 2]])})

    lm.tokenizer = Tokenizer()
    assert lm._prompt_ids("question").tolist() == [[1, 2]]


def test_loss_masks_prefix_and_projects_only_answer_positions() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    embeddings = torch.randn(1, 5, 4)
    labels = torch.tensor([[-100, -100, -100, 1, 2]])
    mask = torch.tensor([[1, 0, 1, 1, 1]])
    lm._embeddings = lambda *args: (embeddings, mask, labels)

    class Encoder:
        def __call__(self, **kwargs):
            assert kwargs["use_causal_mask"] is True
            assert torch.equal(kwargs["attention_mask"], mask)
            return type("Output", (), {"last_hidden_state": embeddings})()

    class Head(torch.nn.Linear):
        def forward(self, inputs):
            assert inputs.shape == (2, 4)
            return super().forward(inputs)

    head = Head(4, 3, bias=False)
    lm.model = type("Model", (), {"encoder": Encoder(), "diffusion_head": head})()
    loss = lm.loss(None, None, None, "question", "answer")
    expected = F.cross_entropy(head(embeddings[:, 2:4, :].reshape(2, 4)), labels[:, 3:].reshape(-1))
    assert torch.allclose(loss, expected)


def test_micro_batch_matches_mean_individual_losses_and_gradients() -> None:
    torch.manual_seed(7)
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm.dtype = torch.float32
    embedding = torch.nn.Embedding(20, 4)
    head = torch.nn.Linear(4, 20)

    class Encoder:
        layers = []

        def __call__(self, *, inputs_embeds, attention_mask, use_causal_mask, **kwargs):
            assert use_causal_mask
            masked = inputs_embeds * attention_mask.unsqueeze(-1)
            return SimpleNamespace(last_hidden_state=masked.cumsum(dim=1))

    lm.model = SimpleNamespace(
        encoder=Encoder(), diffusion_head=head, get_input_embeddings=lambda: embedding,
    )
    lm._prompt_ids = lambda q: torch.tensor([[1, 2]] if q == "short" else [[1, 2, 3, 4]])
    lm._answer_ids = lambda a: torch.tensor([[5, 6]] if a == "short" else [[7, 8, 9]])

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(3, 4)

        def forward(self, features, mask):
            return self.projection(features), mask

    batch_adapter = Adapter()
    single_adapter = copy.deepcopy(batch_adapter)
    features = torch.randn(2, 2, 3)
    masks = torch.tensor([[True, False], [True, True]])
    questions, answers = ["short", "long"], ["long", "short"]
    batch_loss = lm.batch_loss(batch_adapter, features, masks, questions, answers)
    individual_losses = torch.stack([
        lm.loss(single_adapter, features[i], masks[i], questions[i], answers[i])
        for i in range(2)
    ])
    assert torch.allclose(
        lm.batch_losses(batch_adapter, features, masks, questions, answers),
        individual_losses, atol=1e-6,
    )
    single_loss = individual_losses.mean()
    batch_loss.backward()
    single_loss.backward()
    assert torch.allclose(batch_loss, single_loss, atol=1e-6)
    assert torch.allclose(batch_adapter.projection.weight.grad,
                          single_adapter.projection.weight.grad, atol=1e-6)


def test_paired_losses_reuse_adapter_outputs_for_swapped_events() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device, lm.dtype = torch.device("cpu"), torch.float32
    embedding = torch.nn.Embedding(8, 2)
    seen = []

    class Encoder:
        layers = []

        def __call__(self, *, inputs_embeds, **kwargs):
            seen.append(inputs_embeds)
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class Adapter(torch.nn.Module):
        def forward(self, features, mask):
            self.calls = getattr(self, "calls", 0) + 1
            return features + torch.rand_like(features), mask

    lm.model = SimpleNamespace(encoder=Encoder(), diffusion_head=torch.nn.Linear(2, 8),
                               get_input_embeddings=lambda: embedding)
    lm._prompt_ids = lambda q: torch.tensor([[1]])
    lm._answer_ids = lambda a: torch.tensor([[2]])
    adapter = Adapter()
    loss = lm.batch_losses(adapter, torch.zeros(2, 1, 2), torch.ones(2, 1, dtype=torch.bool),
                           ["q1", "q2"], ["a1", "a2"], pair_event_roll=True)
    assert loss.shape == (4,)
    assert adapter.calls == 1
    assert torch.equal(seen[0][:2, 0], seen[0][2:, 0].roll(-1, dims=0))
    encoding = adapter(torch.zeros(2, 1, 2), torch.ones(2, 1, dtype=torch.bool))
    lm.batch_losses(adapter, torch.zeros(2, 1, 2), encoding[1],
                    ["q1", "q2"], ["a1", "a2"], pair_event_roll=True,
                    event_encoding=encoding)
    assert adapter.calls == 2
    torch.testing.assert_close(seen[1][:2, 0], encoding[0][:, 0])
    torch.testing.assert_close(seen[1][2:, 0], encoding[0][:, 0].roll(1, dims=0))


@pytest.mark.parametrize("batch_size", [1, 2])
def test_language_losses_accept_precomputed_event_encoding(batch_size) -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device, lm.dtype = torch.device("cpu"), torch.float32
    embedding = torch.nn.Embedding(8, 2)

    class Encoder:
        layers = []

        def __call__(self, *, inputs_embeds, **kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1))

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(2, 2)
            self.calls = 0

        def forward(self, features, mask):
            self.calls += 1
            return self.projection(features), mask

    lm.model = SimpleNamespace(encoder=Encoder(), diffusion_head=torch.nn.Linear(2, 8),
                               get_input_embeddings=lambda: embedding)
    lm._prompt_ids = lambda q: torch.tensor([[1]])
    lm._answer_ids = lambda a: torch.tensor([[2]])
    adapter = Adapter()
    features = torch.randn(batch_size, 1, 2)
    masks = torch.ones(batch_size, 1, dtype=torch.bool)
    questions, answers = ["q"] * batch_size, ["a"] * batch_size
    expected = lm.batch_losses(adapter, features, masks, questions, answers)
    encoding = adapter(features, masks)
    before = adapter.calls
    actual = lm.batch_losses(adapter, features, masks, questions, answers, event_encoding=encoding)
    torch.testing.assert_close(actual, expected)
    assert adapter.calls == before
    actual.mean().backward()
    assert adapter.projection.weight.grad is not None


def test_voxel_encoder_receives_gradients_and_evaluation_can_precompute() -> None:
    model = VoxelAdapter(
        feature_dim=10, lm_hidden_size=12, max_windows=2, pool_size=2,
        adapter_hidden_size=16, attention_heads=4, transformer_layers=1,
    )
    model.eval()
    features = torch.rand(1, 2, 8, 8, 10)
    mask = torch.tensor([[True, False]])
    direct, direct_mask = model(features, mask)
    encoded, encoded_mask = model(model.encode(features), mask)
    assert torch.allclose(direct, encoded)
    assert torch.equal(direct_mask, encoded_mask)
    direct.sum().backward()
    assert model.encoder[0].weight.grad is not None


def test_event_voxels_use_unsigned_1ms_bins_and_prefetch_in_order(tmp_path) -> None:
    from event_llm.baselines import EventVoxelExtractor

    events = {
        "x": np.array([0, 639, 4, 4, 4, 7, 7], dtype=np.int64),
        "y": np.array([0, 479, 2, 2, 2, 3, 3], dtype=np.int64),
        "t": np.array([0, 19_999, 999, 1_000, 45_000, 2_000, 2_500], dtype=np.int64),
        "p": np.array([1, 0, 1, 1, 1, 1, 0], dtype=np.int64),
    }
    path = tmp_path / "event_npy" / "events.npy"
    path.parent.mkdir()
    np.save(path, events, allow_pickle=True)
    extractor = EventVoxelExtractor(torch.device("cpu"), window_ms=20, max_windows=3, pool_size=8)
    features, mask = extractor.extract(path)
    assert features.shape == (3, 640, 480, 20) and features.dtype == torch.float16
    assert mask.tolist() == [True, False, True]
    counts = torch.expm1(features.float()).round()
    assert counts.sum() == 7
    assert counts[0, 0, 0, 0] == 1
    assert counts[0, 639, 479, 19] == 1  # 19.999 ms -> last bin
    assert counts[0, 4, 2, 0] == 1 and counts[0, 4, 2, 1] == 1  # bins are start-inclusive
    assert counts[0, 7, 3, 2] == 2  # opposite polarities add, never cancel
    assert counts[2, 4, 2, 5] == 1  # 45 ms -> window 2 (starts at 40 ms), bin 5
    assert not counts[1].any()

    examples = [Example("0", "events.npy", "q", "a")] * 2
    cache = FeatureCache(extractor, tmp_path, tmp_path / "cache", enabled=False)
    with cache.prefetch(examples, workers=2):
        assert cache._pending is not None
        prefetched = [cache.get(example)[0] for example in examples]
    assert all(torch.equal(item, features) for item in prefetched)

    np.save(path, {**events, "t": np.array([0, 60_000, 1, 2, 3, 4, 5])}, allow_pickle=True)
    with pytest.raises(ValueError, match="exceeding"):
        extractor.extract(path)


def test_event_clip_adapter_differs_from_f3_clip_only_in_first_convolution() -> None:
    from event_llm.baselines import build_adapter

    config = {
        "clip_feature_dim": 6, "clip_num_patches": 49, "lm_hidden_size": 12,
        "max_windows": 2, "pool_size": 24, "adapter_hidden_size": 16, "attention_heads": 4,
        "transformer_layers": 1, "adapter_variant": "resampler", "resampler_queries": 128,
        "resampler_architecture": "spatial_downsample", "resampler_cls_token": True,
        "event_class_names": [str(i) for i in range(5)],
    }
    event = build_adapter({**config, "backend": "event-clip", "feature_dim": 20, "event_voxel_size": [640, 480]})
    f3 = build_adapter({**config, "backend": "f3-clip", "feature_dim": 32, "f3_input_size": [640, 480]})
    event_shapes = {n: p.shape for n, p in event.named_parameters()}
    f3_shapes = {n: p.shape for n, p in f3.named_parameters()}
    assert event_shapes.keys() == f3_shapes.keys()
    assert {n for n in event_shapes if event_shapes[n] != f3_shapes[n]} == {"spatial_encoder.0.weight"}
    assert event_shapes["spatial_encoder.0.weight"] == (128, 20, 4, 4)
    count = lambda model: sum(p.numel() for p in model.parameters())
    assert count(f3) - count(event) == (32 - 20) * 128 * 4 * 4
    voxels = torch.rand(1, 2, 640, 480, 20, dtype=torch.float16)
    clip = torch.rand(1, 2, 49, 6)
    mask = torch.tensor([[True, False]])
    output, output_mask, logits = event.forward_with_classification((voxels, clip), (mask, mask))
    assert output.shape == (1, 128, 12) and output_mask.all() and logits.shape == (1, 5)
    (output.sum() + logits.sum()).backward()
    assert event.spatial_encoder[0].weight.grad.abs().sum() > 0
    assert event.clip_projection.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="spatial_downsample"):
        build_adapter({**config, "backend": "event-clip", "feature_dim": 20, "event_voxel_size": [640, 480],
                       "resampler_architecture": "conv_mlp"})


def test_clip_aggregation_ignores_empty_windows() -> None:
    model = CLIPAdapter(feature_dim=4, lm_hidden_size=6, adapter_hidden_size=8)
    features = torch.randn(1, 2, 3, 4)
    mask = torch.tensor([[True, False]])
    output, token_mask = model(features, mask)
    features[:, 1] = 1000
    changed, _ = model(features, mask)
    assert token_mask.tolist() == [[True, False, True, True, True]]
    assert torch.allclose(output[:, 2:], changed[:, 2:])


def test_diffusion_masks_answers_and_denoises_in_fixed_steps() -> None:
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm.tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda ids, **kwargs: str(ids))
    embedding = torch.nn.Embedding(8, 4)
    head = torch.nn.Linear(4, 8)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[3] = 10
    seen = []

    class Encoder:
        layers = []

        def __call__(self, *, inputs_embeds, **kwargs):
            seen.append(inputs_embeds)
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    lm.model = SimpleNamespace(
        config=SimpleNamespace(mask_token_id=7, eos_token_id=None),
        encoder=Encoder(), diffusion_head=head, get_input_embeddings=lambda: embedding,
    )
    prefix = torch.randn(1, 3, 4, requires_grad=True)
    prefix_mask = torch.tensor([[True, False, True]])

    def inputs(adapter, features, mask, question, answer=None):
        if answer is None:
            return prefix, prefix_mask, None
        answer_ids = torch.tensor([[1, 2]])
        return (
            torch.cat((prefix, embedding(answer_ids)), dim=1),
            torch.cat((prefix_mask, torch.ones_like(answer_ids)), dim=1),
            torch.tensor([[-100, -100, -100, 1, 2]]),
        )

    lm._embeddings = inputs
    loss = lm.diffusion_loss(
        None, None, None, "q", "a",
        noise=(torch.tensor(0.5), torch.tensor([[True, False]])),
    )
    assert torch.isfinite(loss)
    assert seen[-1].shape == (1, 4, 4)
    text, tokens, nfe = lm.generate_diffusion(
        None, None, None, "q", 5, 3, 2, threshold=None
    )
    assert (text, tokens, nfe) == ("[3, 3, 3, 3, 3]", 5, len(seen) - 1)


@pytest.mark.parametrize("answer_length, masked_count", [(4, 2), (8, 4)])
def test_diffusion_loss_normalizes_by_eligible_answer_tokens(answer_length, masked_count):
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    embedding = torch.nn.Embedding(8, 4)
    prefix = torch.ones(1, 2, 4, requires_grad=True)
    labels = torch.cat((torch.full((1, 2), -100), torch.ones(1, answer_length, dtype=torch.long)), dim=1)
    lm._embeddings = lambda *args, **kwargs: (
        torch.cat((prefix, embedding(labels[:, 2:])), dim=1),
        torch.ones_like(labels), labels,
    )

    class Encoder:
        layers = []

        def __call__(self, **kwargs):
            return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"])

    lm.model = SimpleNamespace(
        config=SimpleNamespace(mask_token_id=7),
        encoder=Encoder(),
        diffusion_head=lambda hidden: hidden[:, :1].expand(-1, 8),
        get_input_embeddings=lambda: embedding,
    )
    mask = torch.arange(answer_length)[None, :] < masked_count
    loss = lm.diffusion_loss(None, None, None, "q", "a", noise=(torch.tensor(0.5), mask))
    assert loss.item() == pytest.approx(np.log(8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_diffusion_zero_mask_sample_returns_differentiable_zero_without_forcing_tokens(monkeypatch, dtype):
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    embeddings = torch.full((1, 3, 4), 10000.0, dtype=dtype, requires_grad=True)
    lm._embeddings = lambda *args, **kwargs: (
        embeddings, torch.ones(1, 3), torch.tensor([[-100, 1, 2]]),
    )
    lm.model = SimpleNamespace(config=SimpleNamespace(mask_token_id=7))
    monkeypatch.setattr(
        torch, "rand", lambda shape, **kwargs: torch.zeros(()) if shape == () else torch.ones(shape) * 0.5,
    )
    loss = lm.diffusion_loss(None, None, None, "q", "a")
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(embeddings.grad, torch.zeros_like(embeddings))


def _diffusion_decoding_model(high_confidence=True, eos_id=None):
    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm.tokenizer = SimpleNamespace(eos_token_id=eos_id, decode=lambda ids, **kwargs: str(ids))
    embedding = torch.nn.Embedding(8, 4)
    head = torch.nn.Linear(4, 8)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[3] = 10 if high_confidence else 0
    calls = []
    attention = SimpleNamespace(diffusion_lm=False)

    class Encoder:
        layers = [SimpleNamespace(self_attn=attention)]

        def __call__(self, *, inputs_embeds, past_key_values, cache_position,
                     position_ids, use_cache, **kwargs):
            cached_length = past_key_values.get_seq_length()
            length = inputs_embeds.shape[1]
            assert cache_position.tolist() == list(range(cached_length, cached_length + length))
            assert torch.equal(position_ids, cache_position.unsqueeze(0))
            calls.append((length, cached_length, use_cache, attention.diffusion_lm))
            if use_cache:
                assert not attention.diffusion_lm
                assert kwargs["use_causal_mask"]
                keys = torch.zeros(1, 1, length, 1)
                past_key_values.update(keys, keys, 0)
            else:
                assert attention.diffusion_lm
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    lm.model = SimpleNamespace(
        config=SimpleNamespace(mask_token_id=7, eos_token_id=eos_id),
        encoder=Encoder(), diffusion_head=head, get_input_embeddings=lambda: embedding,
    )
    lm._embeddings = lambda *args: (
        torch.ones(1, 3, 4), torch.tensor([[True, False, True]]), None,
    )
    return lm, calls


@pytest.mark.parametrize(
    "high_confidence, steps, max_tokens, expected_calls",
    [(True, None, 64, 4), (False, None, 32, 32), (False, 4, 32, 5)],
)
def test_diffusion_adaptive_decoding_resolves_masks_and_counts_cached_forwards(
    high_confidence, steps, max_tokens, expected_calls,
):
    lm, calls = _diffusion_decoding_model(high_confidence)
    text, tokens, nfe = lm.generate_diffusion(
        None, None, None, "q", max_new_tokens=max_tokens, steps=steps,
    )
    assert tokens == max_tokens
    assert "7" not in text
    assert nfe == len(calls) == expected_calls
    assert calls[0] == (2, 0, True, False)
    assert all(length == 32 for length, _, _, _ in calls[1:])
    if max_tokens == 64:
        assert calls[1:] == [
            (32, 2, False, True), (32, 2, True, False), (32, 34, False, True),
        ]


def test_diffusion_seeded_eos_stops_without_unnecessary_forward():
    lm, calls = _diffusion_decoding_model(eos_id=3)
    assert lm.generate_diffusion(None, None, None, "q") == ("[3]", 1, 1)
    assert len(calls) == 1


def test_diffusion_uses_fixed_head_shapes_and_reuses_output_storage():
    lm, calls = _diffusion_decoding_model(high_confidence=False)
    head_shapes, storage_pointers = [], []
    embedding = lm.model.get_input_embeddings()
    embedding_hook = embedding.register_forward_pre_hook(
        lambda module, args: storage_pointers.append(args[0].untyped_storage().data_ptr()),
    )
    head_hook = lm.model.diffusion_head.register_forward_pre_hook(
        lambda module, args: head_shapes.append(args[0].shape),
    )
    try:
        _, tokens, nfe = lm.generate_diffusion(
            None, None, None, "q", max_new_tokens=35, block_size=32, steps=4,
        )
    finally:
        embedding_hook.remove()
        head_hook.remove()
    assert tokens == 35 and nfe == len(calls)
    assert len(set(storage_pointers)) == 1
    denoising_shapes = [shape for shape in head_shapes if len(shape) == 2]
    assert denoising_shapes[:4] == [torch.Size([32, 4])] * 4
    assert denoising_shapes[4:] == [torch.Size([3, 4])] * 2


def test_diffusion_waits_for_masks_before_eos_but_discards_unresolved_tail():
    lm, calls = _diffusion_decoding_model(eos_id=3)

    def head(hidden):
        logits = torch.zeros(*hidden.shape[:-1], 8)
        if hidden.ndim == 2:
            logits[2, 3] = 10
        return logits

    lm.model.diffusion_head = head
    text, tokens, nfe = lm.generate_diffusion(None, None, None, "q", max_new_tokens=8)
    assert (text, tokens, nfe) == ("[0, 0, 3]", 3, 3)
    assert len(calls) == 3


def test_diffusion_temperature_magnitude_changes_denoising_sample(monkeypatch):
    lm, _ = _diffusion_decoding_model()
    with torch.no_grad():
        lm.model.diffusion_head.bias.fill_(-10)
        lm.model.diffusion_head.bias[3] = 0.2
        lm.model.diffusion_head.bias[4] = 0
    monkeypatch.setattr(torch, "multinomial", lambda *args, **kwargs: torch.tensor([[3]]))

    def noise(logits):
        values = torch.full_like(logits, 0.4)
        values[:, 4] = 0.9
        return values

    monkeypatch.setattr(torch, "rand_like", noise)
    cold = lm.generate_diffusion(None, None, None, "q", max_new_tokens=2, temperature=0.01)
    hot = lm.generate_diffusion(None, None, None, "q", max_new_tokens=2, temperature=1)
    assert cold[0] == "[3, 3]"
    assert hot[0] == "[3, 4]"


def _batched_diffusion_model():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device, lm.dtype = torch.device("cpu"), torch.float32
    config = SimpleNamespace(_attn_implementation="sdpa", mask_token_id=15)

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.diffusion_lm = False
            self.qkv = torch.nn.Linear(4, 12)

        def forward(self, hidden, **kwargs):
            query, key, value = self.qkv(hidden).chunk(3, dim=-1)
            return ALL_ATTENTION_FUNCTIONS[config._attn_implementation](
                self, query[:, None], key[:, None], value[:, None],
                None, is_causal=False, **kwargs,
            )[0].flatten(2)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
            for layer in self.layers:
                layer.self_attn = Attention()
            self.calls = 0
            self.perturb_padding = False
            self.fail = False

        def forward(self, inputs_embeds, **kwargs):
            self.calls += 1
            if self.fail:
                raise RuntimeError("encoder failure")
            hidden = inputs_embeds
            padding_mask = kwargs.get("diffusion_padding_mask")
            if self.perturb_padding:
                hidden = hidden.masked_fill(~padding_mask[:, :, None], 10000)
            for layer in self.layers:
                assert layer.self_attn.diffusion_lm
                hidden = hidden + layer.self_attn(
                    hidden, **{
                        key: kwargs[key] for key in ("diffusion_padding_mask", "diffusion_attention_mask")
                        if key in kwargs
                    },
                )
            return SimpleNamespace(last_hidden_state=hidden)

    embedding = torch.nn.Embedding(16, 4).requires_grad_(False)
    lm.model = SimpleNamespace(
        config=config, encoder=Encoder().eval().requires_grad_(False),
        diffusion_head=torch.nn.Linear(4, 16).requires_grad_(False),
        get_input_embeddings=lambda: embedding,
    )
    lm._prompt_ids = lambda q: torch.tensor([[1]] if q == "short" else [[1, 2, 3]])
    lm._answer_ids = lambda a: torch.tensor([[4, 5]] if a == "short" else [[4, 5, 6]])
    return lm


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_batched_diffusion_matches_single_losses_and_gradients(batch_size):
    lm = _batched_diffusion_model()

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(3, 4)

        def forward(self, features, mask):
            return self.projection(features), mask

    batch_adapter = Adapter()
    single_adapter = copy.deepcopy(batch_adapter)
    features = torch.randn(batch_size, 3, 3)
    masks = torch.tensor([[True, False, False], [True, True, True]] * batch_size)[:batch_size]
    questions = ["short", "long"] * batch_size
    answers = ["long", "short"] * batch_size
    questions, answers = questions[:batch_size], answers[:batch_size]
    noises = []
    for i, answer in enumerate(answers):
        mask = torch.ones_like(lm._answer_ids(answer), dtype=torch.bool)
        if i == 1:
            mask.zero_()
        noises.append((torch.tensor(0.2 + i * 0.05), mask))
    batch_losses = lm.batch_diffusion_losses(
        batch_adapter, features, masks, questions, answers, noises=noises,
    )
    assert lm.model.encoder.calls == 1
    single_losses = torch.stack([
        lm.diffusion_loss(single_adapter, features[i], masks[i], questions[i], answers[i], noise=noises[i])
        for i in range(batch_size)
    ])
    torch.testing.assert_close(batch_losses, single_losses)
    batch_losses.mean().backward()
    single_losses.mean().backward()
    torch.testing.assert_close(batch_adapter.projection.weight.grad, single_adapter.projection.weight.grad)
    torch.testing.assert_close(batch_adapter.projection.bias.grad, single_adapter.projection.bias.grad)
    if batch_size > 1:
        assert batch_losses[1].item() == 0


def test_batched_diffusion_padding_isolation_and_precomputed_encoding():
    lm = _batched_diffusion_model()
    encoding = (torch.randn(2, 3, 4, requires_grad=True), torch.tensor([[True, False, False], [True, True, True]]))
    features, masks = torch.ones(2, 3, 3), encoding[1]
    noises = [(torch.tensor(0.5), torch.ones(1, 2, dtype=torch.bool))] * 2
    kwargs = dict(event_encoding=encoding, noises=noises)
    reference = lm.batch_diffusion_losses(
        None, features, masks, ["short", "long"], ["short", "short"], **kwargs,
    )
    lm.model.encoder.perturb_padding = True
    perturbed = lm.batch_diffusion_losses(
        None, features, masks, ["short", "long"], ["short", "short"], **kwargs,
    )
    torch.testing.assert_close(reference, perturbed)
    assert lm.model.encoder.config._attn_implementation == "sdpa"
    assert all(not layer.self_attn.diffusion_lm for layer in lm.model.encoder.layers)
    lm.model.encoder.fail = True
    with pytest.raises(RuntimeError, match="encoder failure"):
        lm.batch_diffusion_losses(None, features, masks, ["short"] * 2, ["short"] * 2, **kwargs)
    assert lm.model.encoder.config._attn_implementation == "sdpa"
    assert all(not layer.self_attn.diffusion_lm for layer in lm.model.encoder.layers)


def test_batched_diffusion_all_zero_masks_returns_differentiable_zeros():
    lm = _batched_diffusion_model()
    event_embeddings = torch.randn(2, 3, 4, requires_grad=True)
    masks = torch.ones(2, 3, dtype=torch.bool)
    losses = lm.batch_diffusion_losses(
        None, torch.ones(2, 3, 3), masks, ["short"] * 2, ["short"] * 2,
        event_encoding=(event_embeddings, masks),
        noises=[(torch.tensor(0.5), torch.zeros(1, 2, dtype=torch.bool))] * 2,
    )
    torch.testing.assert_close(losses, torch.zeros(2))
    losses.mean().backward()
    torch.testing.assert_close(event_embeddings.grad, torch.zeros_like(event_embeddings))
    assert lm.model.encoder.calls == 0


def test_batched_diffusion_loss_stats_scale_selected_block_sums():
    lm = _batched_diffusion_model()
    lm._answer_ids = lambda answer: torch.tensor(
        [[4, 5, 6, 7, 8]] if answer == "five" else [[4, 5]]
    )
    event_embeddings = torch.randn(2, 2, 4, requires_grad=True)
    event_mask = torch.ones(2, 2, dtype=torch.bool)
    features = torch.ones(2, 2, 3)
    noises = [
        (torch.tensor(0.25), torch.ones(1, 5, dtype=torch.bool)),
        (torch.tensor(0.5), torch.ones(1, 2, dtype=torch.bool)),
    ]
    captured = {}
    hook = lm.model.diffusion_head.register_forward_hook(
        lambda module, args, output: captured.update(logits=output.detach().clone())
    )
    try:
        loss_sums, answer_lengths = lm.batch_diffusion_loss_stats(
            None, features, event_mask, ["short", "short"], ["five", "two"],
            event_encoding=(event_embeddings, event_mask), noises=noises,
            block_size=3, block_indices=[1, 0],
        )
    finally:
        hook.remove()

    logits = captured["logits"]
    token_losses = F.cross_entropy(
        logits, torch.tensor([7, 8, 4, 5]), reduction="none",
    )
    expected_selected_sums = torch.stack((
        token_losses[:2].sum() / 0.25,
        token_losses[2:].sum() / 0.5,
    ))
    torch.testing.assert_close(loss_sums, expected_selected_sums * torch.tensor([2, 1]))
    torch.testing.assert_close(answer_lengths, torch.tensor([5, 2]))

    loss_sums.sum().backward()
    assert torch.isfinite(event_embeddings.grad).all()
    assert event_embeddings.grad.abs().sum() > 0

    legacy_losses = lm.batch_diffusion_losses(
        None, features, event_mask, ["short", "short"], ["five", "two"],
        event_encoding=(event_embeddings.detach(), event_mask), noises=noises,
        block_size=3, block_indices=[1, 0],
    )
    torch.testing.assert_close(legacy_losses, expected_selected_sums / torch.tensor([2, 2]))


def test_batched_diffusion_loss_stats_zero_masks_keep_full_counts_and_gradients():
    lm = _batched_diffusion_model()
    event_embeddings = torch.randn(2, 2, 4, requires_grad=True)
    event_mask = torch.ones(2, 2, dtype=torch.bool)
    loss_sums, answer_lengths = lm.batch_diffusion_loss_stats(
        None, torch.ones(2, 2, 3), event_mask, ["short", "short"], ["short", "long"],
        event_encoding=(event_embeddings, event_mask),
        noises=[
            (torch.tensor(0.5), torch.zeros(1, 2, dtype=torch.bool)),
            (torch.tensor(0.5), torch.zeros(1, 3, dtype=torch.bool)),
        ],
        block_size=2, block_indices=[0, 1],
    )
    torch.testing.assert_close(loss_sums, torch.zeros(2))
    torch.testing.assert_close(answer_lengths, torch.tensor([2, 3]))
    loss_sums.sum().backward()
    torch.testing.assert_close(event_embeddings.grad, torch.zeros_like(event_embeddings))
    assert lm.model.encoder.calls == 0


def test_uniform_block_sampling_weights_32_and_4_token_blocks_by_length():
    lm = _batched_diffusion_model()
    lm._answer_ids = lambda _: torch.full((1, 36), 4, dtype=torch.long)
    with torch.no_grad():
        lm.model.diffusion_head.weight.zero_()
        lm.model.diffusion_head.bias.zero_()
    event_mask = torch.ones(1, 1, dtype=torch.bool)
    encoding = (torch.randn(1, 1, 4), event_mask)
    contributions = []
    for index in (0, 1):
        sums, counts = lm.batch_diffusion_loss_stats(
            None, torch.ones(1, 1, 3), event_mask, ["short"], ["answer"],
            event_encoding=encoding, noises=[(torch.tensor(1.0), torch.ones(1, 36, dtype=torch.bool))],
            block_size=32, block_indices=[index],
        )
        contributions.append((sums / counts).item())
    assert contributions[0] / contributions[1] == pytest.approx(8.0)
    assert sum(contributions) / 2 == pytest.approx(math.log(16))


def test_block_diffusion_causal_prefix_and_masked_tail():
    lm = _batched_diffusion_model()
    lm._answer_ids = lambda _: torch.tensor([[4, 5, 6, 7, 8]])
    embeddings = torch.randn(2, 2, 4, requires_grad=True)
    event_mask = torch.tensor([[True, True], [True, False]])
    features = torch.ones(2, 2, 3)
    noises = [(torch.tensor(1.0), torch.ones(1, 5, dtype=torch.bool))] * 2
    observed = {}

    def capture(module, args, kwargs):
        observed["inputs"] = kwargs["inputs_embeds"].detach().clone()
        observed["mask"] = kwargs["diffusion_attention_mask"].clone()

    hook = lm.model.encoder.register_forward_pre_hook(capture, with_kwargs=True)
    head_hook = lm.model.diffusion_head.register_forward_hook(
        lambda module, args, output: observed.update(logits=output.detach().clone())
    )
    try:
        loss = lm.batch_diffusion_losses(
            None, features, event_mask, ["short", "long"], ["a", "a"],
            event_encoding=(embeddings, event_mask), noises=noises,
            block_size=3, block_indices=[1, 0],
        )
    finally:
        hook.remove()
        head_hook.remove()
    assert torch.isfinite(loss).all()
    torch.testing.assert_close(
        loss[0], F.cross_entropy(observed["logits"][:2], torch.tensor([7, 8]))
    )
    loss.mean().backward()
    assert torch.isfinite(embeddings.grad).all()
    # First example: two visual + one prompt + three clean answer tokens, then
    # a three-token block containing two targets and one mask beyond EOS.
    mask = observed["mask"][0, 0]
    assert mask[:6, :6].equal(torch.ones(6, 6, dtype=torch.bool).tril())
    assert not mask[:6, 6:].any()
    assert mask[6:9, :9].all()
    expected_tail = lm.model.get_input_embeddings()(torch.tensor(15))
    torch.testing.assert_close(observed["inputs"][0, 8], expected_tail)
    # The second, shorter sequence has no attention to batch padding.
    assert not observed["mask"][1, :, :, 7:].any()


def test_fully_masked_diffusion_decodes_first_token_and_one_token_blocks():
    lm, calls = _diffusion_decoding_model(high_confidence=True)
    text, tokens, nfe = lm.generate_diffusion(
        None, None, None, "q", max_new_tokens=2, block_size=1, ar_seed=False,
    )
    assert (text, tokens, nfe) == ("[3, 3]", 2, 4)
    assert [call[3] for call in calls] == [False, True, False, True]


@pytest.mark.parametrize("tokens", [[4, 5], [4, 5, 6]])
def test_answer_ids_append_eos_once(tokens):
    class Tokenizer:
        eos_token_id = 6

        def __call__(self, answer, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([tokens]))

    lm = NemotronLanguageModel.__new__(NemotronLanguageModel)
    lm.device = torch.device("cpu")
    lm.tokenizer = Tokenizer()
    lm.model = SimpleNamespace(config=SimpleNamespace(eos_token_id=6))
    assert lm._answer_ids("answer").tolist() == [[4, 5, 6]]

