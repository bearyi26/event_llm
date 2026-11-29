import csv
import io
import json
import re
import threading
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from event_llm.review import make_server


def test_review_renders_and_persists_decisions(tmp_path: Path) -> None:
    event_path = tmp_path / "event_npy/scene/events.npy"
    event_path.parent.mkdir(parents=True)
    np.save(event_path, {
        "x": np.array([0, 1, 0]),
        "y": np.array([0, 0, 1]),
        "t": np.array([0, 20_000, 40_000]),
        "p": np.array([0, 1, 1]),
    })
    review_file = tmp_path / "review.csv"
    fields = ["id", "event_data", "question", "reference", "category", "keep", "review_notes", "extra"]
    row = dict(zip(fields, [
        "id-1", "scene/events.npy", "What?", "A reference.", "", "", "", "preserved",
    ]))
    with review_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)

    replacement_path = tmp_path / "event_npy/scene/replacement.npy"
    np.save(replacement_path, {
        "x": np.array([0]), "y": np.array([0]), "t": np.array([0]), "p": np.array([0]),
    })
    annotations = [
        {"id": identifier, "event_data": event_data, "conversations": [
            {"from": "human", "value": "<event>\nQuestion?"},
            {"from": "gpt", "value": "Answer."},
        ]}
        for identifier, event_data in [
            ("id-1", "scene/events.npy"),
            ("id-2", "scene/events.npy"),
            ("id-3", "scene/replacement.npy"),
        ]
    ]
    (tmp_path / "EventGPT_Instruction_Subset.json").write_text(json.dumps(annotations))

    server = make_server(tmp_path, review_file, port=0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with httpx.Client(base_url=base) as client:
            page = client.get("/")
            assert page.status_code == 200
            token = re.search(r'const token = "([^"]+)"', page.text).group(1)
            assert client.get("/rows").status_code == 403
            assert client.get("/", headers={"Host": "attacker.example"}).status_code == 403
            headers = {"X-Review-Token": token}
            assert client.get("/rows", headers=headers).json()["rows"][0]["question"] == "What?"

            png = client.get("/image", params={"index": 0, "token": token})
            assert png.status_code == 200
            image = Image.open(io.BytesIO(png.content))
            assert image.getpixel((0, 0)) == (0, 0, 255)
            assert image.getpixel((1, 0)) == (255, 0, 0)
            gif = client.get("/animation", params={"index": 0, "token": token})
            assert gif.status_code == 200
            assert Image.open(io.BytesIO(gif.content)).n_frames == 3

            decision = {"id": "id-1", "keep": "yes", "category": "", "review_notes": "note"}
            assert client.post("/decision", headers=headers, json=decision).status_code == 400
            decision["category"] = "object_recognition"
            response = client.post("/decision", headers=headers, json=decision)
            assert response.status_code == 200
            assert response.json()["rows"][0]["keep"] == "yes"
            decision.update(keep="no", review_notes="uncertain\nreference")
            assert client.post("/decision", headers=headers, json=decision).status_code == 200
            assert client.post("/candidates", headers=headers, json={"count": 2}).status_code == 400
            response = client.post("/candidates", headers=headers, json={"count": 1})
            assert response.status_code == 200
            assert [item["id"] for item in response.json()["rows"]] == ["id-1", "id-3"]

        with review_file.open(newline="", encoding="utf-8") as handle:
            saved = list(csv.DictReader(handle))
        assert saved[0] == {**row, "keep": "no", "category": "object_recognition",
                            "review_notes": "uncertain\nreference"}
        assert saved[1]["keep"] == ""
        assert saved[1]["category"] == ""
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
