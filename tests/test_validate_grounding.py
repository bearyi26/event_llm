import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from event_llm import validate_grounding


def test_grounding_cli_accepts_generation_mode(monkeypatch):
    seen = []
    monkeypatch.setattr(validate_grounding, "run", seen.append)
    monkeypatch.setattr(sys, "argv", [
        "validate_grounding", "--data-root", "data", "--annotations", "annotations",
        "--test-jsonl", "test", "--checkpoint", "checkpoint", "--output-dir", "output",
        "--generation-mode", "autoregressive",
    ])
    validate_grounding.main()
    assert seen[0].generation_mode == "autoregressive"


def test_diffusion_grounding_reuses_noise_for_every_condition_and_averages_draws():
    draws = []
    calls = []

    class Model:
        def sample_diffusion_noise(self, answer, eps):
            assert eps == 0.02
            noise = (torch.tensor(0.2 + len(draws) * 0.1), torch.tensor([[True, False]]))
            draws.append(noise)
            return noise

        def diffusion_loss(self, adapter, features, mask, question, answer, eps, noise):
            calls.append(noise)
            assert eps == 0.02
            return features.sum() + noise[0]

    mask = torch.tensor([True])
    conditions = {
        "matched": (torch.tensor([1.0]), mask),
        "swapped": (torch.tensor([2.0]), mask),
        "zero": (torch.tensor([0.0]), mask),
        "swapped_f3": (torch.tensor([3.0]), mask),
        "swapped_clip": (torch.tensor([4.0]), mask),
        "temporal": (torch.tensor([5.0]), mask),
    }
    losses = validate_grounding._condition_losses(
        Model(), None, conditions, "q", "a", "diffusion", 0.02, 3,
    )
    assert len(draws) == 3
    assert len(calls) == 18
    for i, noise in enumerate(draws):
        assert all(call is noise for call in calls[i * 6:(i + 1) * 6])
    assert losses["matched"] == pytest.approx(1.3)
    assert losses["swapped"] - losses["matched"] == pytest.approx(1)


def test_block_diffusion_grounding_reuses_block_and_noise():
    calls = []

    class Model:
        def sample_diffusion_noise(self, answer, eps):
            return torch.tensor(0.5), torch.ones(1, 9, dtype=torch.bool)

        def batch_diffusion_losses(self, adapter, features, masks, questions, answers, **kwargs):
            calls.append(kwargs)
            return features.flatten()[:1]

    conditions = {
        "matched": (torch.tensor([1.0]), torch.tensor([True])),
        "swapped": (torch.tensor([2.0]), torch.tensor([True])),
    }
    validate_grounding._condition_losses(
        Model(), None, conditions, "q", "a", "diffusion", 0.01, 3, 4,
    )
    for i in range(0, len(calls), 2):
        assert calls[i]["noises"][0] is calls[i + 1]["noises"][0]
        assert calls[i]["block_indices"] == calls[i + 1]["block_indices"]
        assert calls[i]["block_size"] == 4


def test_global_diffusion_grounding_uses_block_corrected_per_answer_loss():
    class Model:
        def sample_diffusion_noise(self, answer, eps):
            return torch.tensor(0.5), torch.ones(1, 36, dtype=torch.bool)

        def batch_diffusion_loss_stats(self, adapter, features, masks, questions, answers, **kwargs):
            assert kwargs["block_indices"] is not None
            return features.flatten()[:1] * 64, torch.tensor([36])

    mask = torch.tensor([True])
    losses = validate_grounding._condition_losses(
        Model(), None, {"matched": (torch.tensor([1.0]), mask)}, "q", "a",
        "diffusion", 0.01, 1, 32, True,
    )
    assert losses["matched"] == pytest.approx(64 / 36)
from event_llm.data import Example
from event_llm.models import GroundedEventAdapter, ResamplerEventAdapter


@pytest.mark.parametrize(
    "checkpoint_mode,generation_mode,expected_mode",
    [
        ("autoregressive", None, "autoregressive"),
        ("diffusion", None, "diffusion"),
        ("joint", None, "diffusion"),
        ("joint", "autoregressive", "autoregressive"),
        ("autoregressive", "diffusion", "diffusion"),
        ("diffusion", "autoregressive", "autoregressive"),
    ],
)
def test_grounding_validation_uses_disjoint_events_and_preserves_output(
    tmp_path, monkeypatch, checkpoint_mode, generation_mode, expected_mode,
):
    examples = [
        Example("0", "a.npy", "question", "answer"),
        Example("1", "event_npy/a.npy", "question", "answer"),
        Example("2", "b.npy", "question", "answer"),
    ]
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("test")
    digest = hashlib.sha256(json.dumps([e.id for e in examples]).encode()).hexdigest()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = {
        "backend": "f3", "mode": checkpoint_mode, "lm_model": "model",
        "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "validation_ids_sha256": digest, "train_limit": 3, "validation_limit": 3,
        "validation_fraction": 0.05, "seed": 42,
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    torch.save(torch.nn.Linear(1, 1).state_dict(), checkpoint / "adapter.pt")
    generation_modes = []
    objective_modes = []

    class Cache:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, example):
            return torch.tensor([
                1.0 if example.event_data.removeprefix("event_npy/") == "a.npy" else 2.0
            ]), torch.tensor([True])

    class Model:
        def __init__(self, *args):
            pass

        def generate(self, adapter, features, mask, question, max_new_tokens):
            generation_modes.append("autoregressive")
            return ("answer" if features.item() == 1 else "other"), 1, 1

        def generate_diffusion(self, adapter, features, mask, question, max_new_tokens):
            generation_modes.append("diffusion")
            return ("answer" if features.item() == 1 else "other"), 1, 1

        def loss(self, adapter, features, mask, question, answer):
            objective_modes.append("autoregressive")
            return features[0]

        def sample_diffusion_noise(self, answer, eps):
            return torch.tensor(eps), torch.tensor([[True]])

        def diffusion_loss(self, adapter, features, mask, question, answer, eps, noise):
            objective_modes.append("diffusion")
            return features[0]

        def embedding_rms(self, adapter, features, mask, question):
            return 2.0, 4.0

    monkeypatch.setattr(validate_grounding, "load_eventgpt_examples", lambda path: examples)
    monkeypatch.setattr(validate_grounding, "read_reviewed_examples", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        validate_grounding, "select_train_validation_examples", lambda *args, **kwargs: ([], examples, 0)
    )
    monkeypatch.setattr(validate_grounding, "build_extractor", lambda *args: object())
    monkeypatch.setattr(validate_grounding, "build_adapter", lambda config: torch.nn.Linear(1, 1))
    monkeypatch.setattr(validate_grounding, "FeatureCache", Cache)
    monkeypatch.setattr(validate_grounding, "NemotronLanguageModel", Model)
    output = tmp_path / "output"
    args = SimpleNamespace(
        data_root=tmp_path, annotations=tmp_path / "annotations.json", test_jsonl=test_file,
        checkpoint=checkpoint, output_dir=output, cache_dir=tmp_path / "cache",
        count=3, test_count=100, max_new_tokens=4, device="cpu",
        validation_data_root=None, generation_mode=generation_mode,
    )
    validate_grounding.run(args)
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [row["swapped_event_data"] for row in rows] == ["b.npy", "b.npy", "a.npy"]
    assert [row["zero_loss"] for row in rows] == [0, 0, 0]
    assert generation_modes == [expected_mode] * 3
    assert set(objective_modes) == {expected_mode}
    from event_llm.score_predictions import load_predictions
    assert len(load_predictions(output / "predictions.jsonl")) == 3
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["mode"] == expected_mode
    assert metrics["matched_better_fraction"] == pytest.approx(2 / 3)
    assert metrics["token_f1"] == pytest.approx(2 / 3)
    assert metrics["mean_event_to_text_rms_ratio"] == pytest.approx(0.5)
    assert metrics["temporal_shuffled_examples"] == 0
    assert metrics["temporal_shuffled_loss"] is None
    if expected_mode == "diffusion":
        assert metrics["diffusion_noise_draws"] == 4
        assert metrics["diffusion_loss_normalization"] == "eligible_answer_tokens"
    with pytest.raises(FileExistsError):
        validate_grounding.run(args)
    test_file.write_text("different")
    with pytest.raises(ValueError, match="fixed test file"):
        validate_grounding.run(args)


@pytest.mark.parametrize("backend", ["f3", "clip", "f3-clip", "event-clip"])
def test_grounding_ablation_swaps_individual_modalities_and_shuffles_windows(tmp_path, monkeypatch, backend):
    examples = [
        Example("0", "a.npy", "question", "answer"),
        Example("1", "b.npy", "question", "answer"),
    ]
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("test")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = {
        "backend": backend, "mode": "autoregressive", "lm_model": "model",
        "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "validation_ids_sha256": hashlib.sha256(json.dumps(["0", "1"]).encode()).hexdigest(),
        "train_limit": 2, "validation_limit": 2, "validation_fraction": 0.05, "seed": 42,
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    torch.save(torch.nn.Linear(1, 1).state_dict(), checkpoint / "adapter.pt")

    class FusedExtractor:
        pass

    class Cache:
        def __init__(self, extractor, *args, **kwargs):
            if backend in ("f3-clip", "event-clip"):
                assert isinstance(extractor, FusedExtractor)
                assert kwargs["enabled"] is True

        def get(self, example):
            f3, mask = (
                (torch.tensor([1., 2., 0.]), torch.tensor([True, True, False]))
                if example.id == "0" else
                (torch.tensor([4., 0., 6.]), torch.tensor([True, False, True]))
            )
            clip = 10 * f3
            if backend in ("f3-clip", "event-clip"):
                return (f3, clip), (mask, mask.clone())
            return (f3 if backend == "f3" else clip), mask

    class Model:
        def __init__(self, *args):
            pass

        def generate(self, adapter, features, mask, question, max_new_tokens):
            return "answer", 1, 1

        def loss(self, adapter, features, mask, question, answer):
            def value(part, valid):
                return (part * valid * torch.tensor([1., 10., 100.])).sum()
            if isinstance(features, tuple):
                return value(features[0], mask[0]) + 1000 * value(features[1], mask[1])
            return value(features, mask)

        def embedding_rms(self, adapter, features, mask, question):
            return 2.0, 4.0

    monkeypatch.setattr(validate_grounding, "load_eventgpt_examples", lambda path: examples)
    monkeypatch.setattr(validate_grounding, "read_reviewed_examples", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        validate_grounding, "select_train_validation_examples", lambda *args, **kwargs: ([], examples, 0)
    )
    monkeypatch.setattr(validate_grounding, "F3CLIPFeatureExtractor", FusedExtractor)
    monkeypatch.setattr(
        validate_grounding, "build_extractor",
        lambda *args: FusedExtractor() if backend in ("f3-clip", "event-clip") else object(),
    )
    monkeypatch.setattr(validate_grounding, "build_adapter", lambda config: torch.nn.Linear(1, 1))
    monkeypatch.setattr(validate_grounding, "FeatureCache", Cache)
    monkeypatch.setattr(validate_grounding, "F3CLIPFeatureCache", Cache)
    monkeypatch.setattr(validate_grounding, "NemotronLanguageModel", Model)
    output = tmp_path / "output"
    args = SimpleNamespace(
        data_root=tmp_path, annotations=tmp_path / "annotations.json", test_jsonl=test_file,
        checkpoint=checkpoint, output_dir=output, cache_dir=tmp_path / "cache",
        count=2, test_count=100, max_new_tokens=4, device="cpu", validation_data_root=None,
    )
    validate_grounding.run(args)
    branch = "event" if backend == "event-clip" else "f3"
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    metrics = json.loads((output / "metrics.json").read_text())
    assert rows[0]["temporal_permutation"] == [1, 0, 2]
    assert rows[1]["temporal_permutation"] == [2, 1, 0]
    assert metrics["temporal_shuffled_examples"] == 2
    assert all(row["zero_loss"] == 0 for row in rows)
    if backend in ("f3-clip", "event-clip"):
        assert rows[0]["matched_loss"] == 210021
        assert rows[0]["swapped_both_loss"] == rows[0]["swapped_loss"] == 6040604
        assert rows[0][f"swapped_{branch}_loss"] == 210604
        assert rows[0]["swapped_clip_loss"] == 6040021
        assert rows[0]["temporal_shuffled_loss"] == 120012
        assert rows[1]["temporal_shuffled_loss"] == 4060406
        assert metrics[f"swapped_{branch}_examples"] == metrics["swapped_clip_examples"] == 2
        assert metrics["swapped_both_loss"] == metrics["swapped_loss"]
    else:
        scale = 1 if backend == "f3" else 10
        assert rows[0]["matched_loss"] == 21 * scale
        assert rows[0]["swapped_loss"] == 604 * scale
        assert rows[0]["temporal_shuffled_loss"] == 12 * scale
        assert "swapped_f3_loss" not in rows[0] and "swapped_event_loss" not in rows[0]


def test_temporal_shuffle_preserves_empty_windows_and_skips_single_valid_window():
    features = (torch.tensor([1, 2, 3, 4]), torch.tensor([10, 20, 30, 40]))
    masks = (torch.tensor([True, False, True, False]), torch.tensor([True, False, False, False]))
    shuffled, shuffled_masks, permutation = validate_grounding._shuffle_windows(features, masks)
    assert permutation == [2, 1, 0, 3]
    assert shuffled[0].tolist() == [3, 2, 1, 4]
    assert shuffled[1].tolist() == [30, 20, 10, 40]
    assert shuffled_masks[1].tolist() == [False, False, True, False]
    assert validate_grounding._shuffle_windows(torch.ones(3, 2), torch.tensor([False, True, False])) is None
    with pytest.raises(ValueError, match="matching structures"):
        validate_grounding._shuffle_windows(features, masks[0])


@pytest.mark.parametrize("adapter_type", [GroundedEventAdapter, ResamplerEventAdapter])
def test_class_diagnostic_handles_unknown_and_known_synsets(adapter_type):
    adapter = adapter_type(
        feature_dim=4, lm_hidden_size=6, max_windows=1, pool_size=1,
        adapter_hidden_size=8, attention_heads=2, transformer_layers=1,
        num_event_classes=2,
    ).eval()
    with torch.no_grad():
        adapter.event_classifier.weight.zero_()
        adapter.event_classifier.bias.copy_(torch.tensor([2.0, 0.0]))
    indices = {"n00000001": 0, "n00000002": 1}
    features, mask = torch.randn(1, 1, 1, 4), torch.tensor([True])
    with torch.inference_mode():
        assert validate_grounding._class_correct(
            adapter, indices, "n00000001/n00000001_1.npy", features, mask, torch.device("cpu")
        ) == (True, True)
        assert validate_grounding._class_correct(
            adapter, indices, "other/other_1.npy", features, mask, torch.device("cpu")
        ) is None


def test_class_diagnostic_accepts_fused_features():
    adapter = ResamplerEventAdapter(
        feature_dim=4, clip_feature_dim=6, clip_num_patches=3, lm_hidden_size=6,
        max_windows=1, pool_size=1, adapter_hidden_size=8, attention_heads=2,
        transformer_layers=1, num_event_classes=2,
    ).eval()
    with torch.no_grad():
        adapter.event_classifier.weight.zero_()
        adapter.event_classifier.bias.copy_(torch.tensor([2.0, 0.0]))
    features = (torch.randn(1, 1, 1, 4), torch.randn(1, 3, 6))
    masks = (torch.tensor([True]), torch.tensor([True]))
    result = validate_grounding._class_correct(
        adapter, {"n00000001": 0, "n00000002": 1},
        "n00000001/n00000001_1.npy", features, masks, torch.device("cpu"),
    )
    assert result == (True, True)
