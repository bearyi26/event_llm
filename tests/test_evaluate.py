import json
from pathlib import Path

import pytest
import torch

from event_llm import evaluate
from event_llm.cli import _build_parser
from event_llm.data import Example


@pytest.mark.parametrize("fail_second", [False, True])
def test_scoring_logs_each_result_and_retains_partial_results(
    tmp_path: Path, monkeypatch, capsys, fail_second: bool,
) -> None:
    examples = [
        Example("one", "one.npy", "question 1", "reference 1", "object_recognition"),
        Example("two", "two.npy", "question 2", "reference 2", "action_interpretation"),
    ]
    test_file = tmp_path / "test.jsonl"
    test_file.touch()
    event_file = tmp_path / "event.npy"
    event_file.touch()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = {
        "feature_dim": 1, "lm_hidden_size": 1, "max_windows": 1, "pool_size": 1,
        "adapter_hidden_size": 1, "attention_heads": 1, "transformer_layers": 1,
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    torch.save(torch.nn.Linear(1, 1).state_dict(), checkpoint / "adapter.pt")
    output = tmp_path / "evaluation"
    instances = []

    class Cache:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, example):
            return torch.ones(1), torch.ones(1, dtype=torch.bool)

    class LanguageModel:
        hidden_size = 1

        def __init__(self, *args, **kwargs):
            pass

        def generate(self, adapter, features, mask, question, max_new_tokens):
            return f"answer to {question}", 3, 3

    class Scorer:
        model = "test-model"

        def __init__(self, **kwargs):
            self.count = 0
            self.closed = False
            instances.append(self)

        def score(self, question, reference, prediction):
            self.count += 1
            if self.count == 2:
                saved = (output / "scores.jsonl").read_text().splitlines()
                assert len(saved) == 1
                if fail_second:
                    raise RuntimeError("simulated scorer failure")
            return {"score": 2 if self.count == 1 else 4, "reason": f"reason {self.count}"}

        def close(self):
            self.closed = True

    monkeypatch.setattr(evaluate, "read_reviewed_examples", lambda *args, **kwargs: examples)
    monkeypatch.setattr(evaluate, "resolve_event_path", lambda *args: event_file)
    monkeypatch.setattr(evaluate, "build_extractor", lambda *args: object())
    monkeypatch.setattr(evaluate, "FeatureCache", Cache)
    monkeypatch.setattr(evaluate, "NemotronLanguageModel", LanguageModel)
    monkeypatch.setattr(evaluate, "build_adapter", lambda config: torch.nn.Linear(1, 1))
    monkeypatch.setattr(evaluate, "OpenAICompatibleScorer", Scorer)
    args = _build_parser().parse_args([
        "evaluate", "--test-jsonl", str(test_file), "--test-count", "2",
        "--checkpoint", str(checkpoint), "--output-dir", str(output), "--device", "cpu", "--score",
    ])

    if fail_second:
        with pytest.raises(RuntimeError, match="simulated scorer failure"):
            evaluate.run_evaluation(args)
    else:
        evaluate.run_evaluation(args)

    records = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert records[0] == {
        "index": 1, "total": 2, "id": "one", "category": "object_recognition",
        "llm_score": 2, "llm_reason": "reason 1", "running_mean_llm_score": 2.0,
    }
    log = capsys.readouterr().out
    assert "[score 1/2] id=one category=object_recognition score=2/5 running_mean=2.00" in log
    assert instances[0].closed
    if fail_second:
        assert len(records) == 1
        assert not (output / "metrics.json").exists()
    else:
        assert records[1]["running_mean_llm_score"] == 3.0
        assert "[score 2/2] id=two category=action_interpretation score=4/5 running_mean=3.00" in log
        assert json.loads((output / "metrics.json").read_text())["mean_llm_score"] == 3.0
        predictions = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        assert [row["llm_score"] for row in predictions] == [2, 4]
