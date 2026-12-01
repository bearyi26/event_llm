import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from event_llm import validate_grounding
from event_llm.data import Example
from event_llm.models import GroundedEventAdapter, ResamplerEventAdapter


def test_grounding_validation_uses_disjoint_events_and_preserves_output(tmp_path, monkeypatch):
    examples = [
        Example("0", "a.npy", "question", "answer"),
        Example("1", "a.npy", "question", "answer"),
        Example("2", "b.npy", "question", "answer"),
    ]
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("test")
    digest = hashlib.sha256(json.dumps([e.id for e in examples]).encode()).hexdigest()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = {
        "backend": "f3", "mode": "autoregressive", "lm_model": "model",
        "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "validation_ids_sha256": digest, "train_limit": 3, "validation_limit": 3,
        "validation_fraction": 0.05, "seed": 42,
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    torch.save(torch.nn.Linear(1, 1).state_dict(), checkpoint / "adapter.pt")

    class Cache:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, example):
            return torch.tensor([1.0 if example.event_data == "a.npy" else 2.0]), torch.tensor([True])

    class Model:
        def __init__(self, *args):
            pass

        def generate(self, adapter, features, mask, question, max_new_tokens):
            return ("answer" if features.item() == 1 else "other"), 1, 1

        def loss(self, adapter, features, mask, question, answer):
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
        validation_data_root=None,
    )
    validate_grounding.run(args)
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [row["swapped_event_data"] for row in rows] == ["b.npy", "b.npy", "a.npy"]
    assert [row["zero_loss"] for row in rows] == [0, 0, 0]
    from event_llm.score_predictions import load_predictions
    assert len(load_predictions(output / "predictions.jsonl")) == 3
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["matched_better_fraction"] == pytest.approx(2 / 3)
    assert metrics["token_f1"] == pytest.approx(2 / 3)
    assert metrics["mean_event_to_text_rms_ratio"] == pytest.approx(0.5)
    with pytest.raises(FileExistsError):
        validate_grounding.run(args)
    test_file.write_text("different")
    with pytest.raises(ValueError, match="fixed test file"):
        validate_grounding.run(args)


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
