import json

import numpy as np
import pytest
from PIL import Image

from event_llm import visualize


def test_training_plot_marks_transition_and_handles_missing_validation(tmp_path, monkeypatch):
    seen = {}

    def chart(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs

    monkeypatch.setattr(visualize, "_chart", chart)
    visualize.render_training([
        {"epoch": 1, "train_loss": 2, "validation_loss": None, "training_phase": "adapter"},
        {"epoch": 2, "train_loss": 1.5, "validation_loss": 1.1, "training_phase": "joint"},
    ], tmp_path / "training.png")
    assert seen["kwargs"]["phase_boundary"] == 2
    assert seen["args"][4][0][2] == [(1, 2), (2, 1.5)]
    assert seen["args"][4][1][2] == [(2, 1.1)]


def test_grounding_plot_uses_correct_loss_differences(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(visualize, "_chart", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs))
    visualize.render_grounding([
        {"matched_loss": 1, "swapped_loss": 1.5, "zero_loss": 0.8},
        {"matched_loss": 2, "swapped_loss": 1, "zero_loss": 3},
    ], tmp_path / "grounding.png")
    series = seen["args"][4]
    assert series[0][2] == [(1, 0.5), (2, -1)]
    assert [value for _, value in series[1][2]] == pytest.approx([-0.2, 1])
    assert seen["kwargs"]["zero_line"] is True
    assert "1/2" in seen["args"][1]


def test_visualization_creates_pngs_and_rejects_bad_values(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(json.dumps({"epoch": 1, "train_loss": 1.2, "validation_loss": 1.0}) + "\n")
    grounding = tmp_path / "predictions.jsonl"
    grounding.write_text(json.dumps({"matched_loss": 1, "swapped_loss": 2, "zero_loss": 1.5}) + "\n")
    output = tmp_path / "plots"
    monkeypatch.setattr("sys.argv", [
        "visualize", "--metrics", str(metrics), "--grounding-predictions", str(grounding),
        "--output-dir", str(output),
    ])
    visualize.main()
    for path in (output / "training.png", output / "grounding.png"):
        with Image.open(path) as image:
            assert image.size == (1100, 650) and image.format == "PNG"
    with pytest.raises(ValueError, match="finite"):
        visualize.render_training([{"epoch": 1, "train_loss": float("nan")}], tmp_path / "bad.png")


def test_examples_render_event_polarity_and_escape_text(tmp_path):
    event = tmp_path / "event_npy" / "scene.npy"
    event.parent.mkdir()
    np.save(event, {
        "x": np.array([0, 1]), "y": np.array([0, 0]),
        "t": np.array([0, 1]), "p": np.array([0, 1]),
    })
    directory = tmp_path / "visualizations"
    rows = [{"event_data": "scene.npy", "reference": "<reference>", "prediction": "example"}]
    visualize.render_examples(rows, tmp_path, directory, 1)
    page = (directory / "examples_epoch_001.html").read_text()
    assert "&lt;reference&gt;" in page and "<reference>" not in page
    assert json.loads((directory / "examples_epoch_001.json").read_text()) == rows
    with Image.open(next((directory / "events").glob("*.png"))) as image:
        assert image.getpixel((0, 0)) == (0, 0, 255)
        assert image.getpixel((1, 0)) == (255, 0, 0)
