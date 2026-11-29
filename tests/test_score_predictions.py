import json
import sys
from pathlib import Path

import httpx
import pytest

from event_llm import score_predictions, scoring
from event_llm.scoring import GEMINI_BASE_URL


@pytest.mark.parametrize("fail_second", [False, True])
def test_score_only_uses_saved_predictions_and_preserves_partial_scores(
    tmp_path: Path, monkeypatch, capsys, fail_second: bool,
) -> None:
    source = tmp_path / "predictions.jsonl"
    rows = [
        {"id": "a", "category": "object_recognition", "question": "q1",
         "reference": "r1", "prediction": "p1", "generation_seconds": 0.1},
        {"id": "b", "category": "scene_relationships", "question": "q2",
         "reference": "r2", "prediction": "p2", "generation_seconds": 0.2},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "results"
    scorers = []

    class Scorer:
        def __init__(self, *, model, base_url, api_key, timeout_seconds):
            assert base_url == GEMINI_BASE_URL
            assert api_key == "private-test-key"
            self.model = model or "gemini-4-carbon"
            self.base_url = base_url
            self.count = 0
            self.closed = False
            scorers.append(self)

        def score(self, question, reference, prediction):
            self.count += 1
            if self.count == 2 and fail_second:
                raise RuntimeError("API failed")
            return {"score": 2 if self.count == 1 else 4, "reason": f"reason {self.count}"}

        def close(self):
            self.closed = True

    monkeypatch.setattr(score_predictions, "OpenAICompatibleScorer", Scorer)
    monkeypatch.setattr(score_predictions.getpass, "getpass", lambda prompt: "private-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    monkeypatch.setattr(sys, "argv", [
        "score_predictions", "--input", str(source), "--output-dir", str(output), "--prompt-api-key",
    ])
    if fail_second:
        with pytest.raises(RuntimeError, match="API failed"):
            score_predictions.main()
    else:
        score_predictions.main()

    log = capsys.readouterr().out
    assert "[score 1/2]" in log
    assert "private-test-key" not in log
    progress = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert progress[0]["id"] == "a"
    assert scorers[0].closed
    assert [json.loads(line) for line in source.read_text().splitlines()] == rows
    if fail_second:
        assert len(progress) == 1
        assert not (output / "score_metrics.json").exists()
    else:
        assert len(progress) == 2
        scored = [json.loads(line) for line in (output / "scored_predictions.jsonl").read_text().splitlines()]
        assert [row["llm_score"] for row in scored] == [2, 4]
        assert scored[0]["generation_seconds"] == 0.1
        metrics = json.loads((output / "score_metrics.json").read_text())
        assert metrics["mean_llm_score"] == 3.0
        assert metrics["categories"]["object_recognition"]["mean_llm_score"] == 2.0
        assert "private-test-key" not in (output / "score_metrics.json").read_text()

    with pytest.raises(FileExistsError, match="choose a different --output-dir"):
        score_predictions.main()
    assert len(scorers) == 1


def test_score_only_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.jsonl"
    row = {"id": "same", "category": "x", "question": "q", "reference": "r", "prediction": ""}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Duplicate prediction ID"):
        score_predictions.load_predictions(path)


def test_score_only_uses_google_api_key_from_environment(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "predictions.jsonl"
    source.write_text(json.dumps({
        "id": "a", "category": "object", "question": "q",
        "reference": "r", "prediction": "p",
    }) + "\n")
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OPENAI_BASE_URL", "EVENT_LLM_SCORER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-key")

    def handle(request):
        assert str(request.url) == f"{GEMINI_BASE_URL}/chat/completions"
        assert request.headers["Authorization"] == "Bearer google-test-key"
        assert json.loads(request.content)["model"] == "gemini-4-carbon"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '```json\n{"score": 5, "reason": "correct"}\n```'}}],
        })

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(scoring.httpx, "Client", lambda **kwargs: client)
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [
        "score_predictions", "--input", str(source), "--output-dir", str(output),
    ])
    score_predictions.main()
    assert json.loads((output / "score_metrics.json").read_text())["mean_llm_score"] == 5
