from __future__ import annotations

import csv
import io
import json
import os
import random
import secrets
import tempfile
from argparse import Namespace
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from event_llm.data import CATEGORIES, load_event_stream, load_eventgpt_examples, resolve_event_path


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Event question review</title>
<style>
body {font: 16px system-ui, sans-serif; margin: 0; color: #172033; background: #f3f5f8}
main {max-width: 1400px; margin: auto; padding: 20px}
h1 {margin: 0 0 8px} h2 {font-size: 1.1rem; margin: 0 0 12px}
.hint, .counts {color: #475569; line-height: 1.5}
.layout {display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px}
.card {background: white; border: 1px solid #dbe1ea; border-radius: 8px; padding: 18px; min-width: 0}
.images {display: grid; grid-template-columns: 1fr 1fr; gap: 10px}
figure {margin: 0} figcaption {margin: 6px 0; font-size: .9rem}
img {width: 100%; background: white; border: 1px solid #dbe1ea; image-rendering: pixelated}
label {display: block; font-weight: 600; margin-top: 16px}
select, textarea {box-sizing: border-box; width: 100%; font: inherit; margin-top: 5px; padding: 8px}
textarea {min-height: 75px} .buttons {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px}
button {font: inherit; cursor: pointer; border: 1px solid #94a3b8; border-radius: 5px; padding: 9px 16px; background: #fff}
button.yes {background: #087443; color: white; border-color: #087443}
button.no {background: #b3261e; color: white; border-color: #b3261e}
button:disabled {opacity: .45; cursor: default} #message {min-height: 1.5em; color: #a11b15}
p.answer {white-space: pre-wrap; line-height: 1.5} code {overflow-wrap: anywhere}
@media (max-width: 800px) {.layout {grid-template-columns: 1fr}}
</style></head><body><main>
<h1>Event question review</h1>
<p class="hint">Red = positive events; blue = negative events. The animation shows successive
20 ms slices, slowed down for viewing; the accumulated image shows all events. These are event
visualizations, not original color images, so some reference claims may not be verifiable.</p>
<p id="progress" class="counts"></p><p id="counts" class="counts"></p>
<p id="message" role="status" aria-live="polite"></p>
<div class="layout"><section class="card"><h2>Event stream</h2>
<p><code id="path"></code></p><div class="images">
<figure><img id="animation" alt="Animated event stream"><figcaption>20 ms slices (looping)</figcaption></figure>
<figure><img id="image" alt="Accumulated event stream"><figcaption>All events accumulated</figcaption></figure>
</div></section><section class="card"><h2>Question and ground truth</h2>
<label>Question</label><p id="question" class="answer"></p>
<label>Reference answer</label><p id="reference" class="answer"></p>
<label for="category">Category</label><select id="category">
<option value="">Select a category</option><option value="object_recognition">Object recognition</option>
<option value="action_interpretation">Action interpretation</option>
<option value="scene_relationships">Scene relationships</option></select>
<label for="notes">Review notes</label><textarea id="notes"></textarea>
<p class="hint">Category and notes are saved when you click Yes or No.</p>
<p id="decision"></p><div class="buttons">
<button id="yes" class="yes">Yes — accept</button><button id="no" class="no">No — reject</button>
</div></section></div><div class="buttons">
<button id="previous">Previous</button><button id="next">Next</button>
<button id="unreviewed">Next unreviewed</button>
<button id="add">Add 20 replacement candidates</button>
</div></main><script>
const token = __TOKEN__;
let index = 0, rows = [], busy = false;
const el = id => document.getElementById(id);
async function request(path, options = {}) {
  const response = await fetch(path, {...options, headers: {'X-Review-Token': token, ...options.headers}});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}
function show() {
  const row = rows[index];
  el('progress').textContent = `Question ${index + 1} of ${rows.length}`;
  const accepted = rows.filter(r => ['yes', 'true', '1'].includes(r.keep.trim().toLowerCase()));
  el('counts').textContent = `Accepted: ${accepted.length} · Rejected: ${rows.filter(r => ['no', 'false', '0'].includes(r.keep.trim().toLowerCase())).length} · Unreviewed: ${rows.filter(r => !r.keep.trim()).length} | Accepted by category: ` +
    ['object_recognition', 'action_interpretation', 'scene_relationships']
      .map(c => `${c.replaceAll('_', ' ')}: ${accepted.filter(r => r.category === c).length}`).join(' · ');
  el('path').textContent = row.event_data;
  el('question').textContent = row.question;
  el('reference').textContent = row.reference;
  el('category').value = row.category;
  el('notes').value = row.review_notes;
  el('decision').textContent = `Decision: ${row.keep || 'not reviewed'}`;
  el('previous').disabled = index === 0;
  el('next').disabled = index === rows.length - 1;
  el('image').src = `/image?index=${index}&token=${encodeURIComponent(token)}`;
  el('animation').src = `/animation?index=${index}&token=${encodeURIComponent(token)}`;
}
async function save(keep) {
  if (busy) return;
  busy = true;
  el('message').textContent = 'Saving...';
  try {
    rows = (await request('/decision', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id: rows[index].id, keep, category: el('category').value,
                            review_notes: el('notes').value})})).rows;
    el('message').textContent = 'Saved to CSV.';
    if (index < rows.length - 1) index++;
    show();
  } catch (error) { el('message').textContent = `Not saved: ${error.message}`; }
  finally { busy = false; }
}
el('yes').onclick = () => save('yes'); el('no').onclick = () => save('no');
el('previous').onclick = () => { if (!busy && index > 0) { index--; show(); } };
el('next').onclick = () => { if (!busy && index < rows.length - 1) { index++; show(); } };
el('unreviewed').onclick = () => {
  if (busy) return;
  const next = rows.findIndex((r, i) => i > index && !r.keep.trim());
  const first = rows.findIndex(r => !r.keep.trim());
  if (next >= 0 || first >= 0) { index = next >= 0 ? next : first; show(); }
  else el('message').textContent = 'All questions have a decision.';
};
el('add').onclick = async () => {
  if (busy) return;
  busy = true;
  el('message').textContent = 'Finding replacement candidates...';
  try {
    const oldLength = rows.length;
    rows = (await request('/candidates', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({count: 20})})).rows;
    index = oldLength;
    show();
    el('message').textContent = 'Added 20 unreviewed candidates. Assign a category before accepting.';
  } catch (error) { el('message').textContent = `Could not add candidates: ${error.message}`; }
  finally { busy = false; }
};
for (const id of ['image', 'animation']) el(id).onerror = () => {
  el('message').textContent = 'Could not render the event stream. Check the server output.';
};
request('/rows').then(data => { rows = data.rows; show(); })
  .catch(error => { el('message').textContent = `Could not load review: ${error.message}`; });
</script></body></html>"""


class ReviewStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.read()

    def read(self) -> tuple[list[str], list[dict[str, str]]]:
        with self.path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            required = {"id", "event_data", "question", "reference", "category", "keep", "review_notes"}
            if not required.issubset(fields) or len(fields) != len(set(fields)):
                raise ValueError(f"Review CSV must have unique columns including: {', '.join(sorted(required))}")
            rows = list(reader)
        if not rows:
            raise ValueError("Review CSV has no questions")
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError("Review CSV contains malformed rows")
        ids = [row["id"] for row in rows]
        if any(not identifier for identifier in ids) or len(ids) != len(set(ids)):
            raise ValueError("Review CSV must contain unique non-empty IDs")
        return fields, rows

    def decide(self, identifier: str, keep: str, category: str, notes: str) -> list[dict[str, str]]:
        if keep not in {"yes", "no"}:
            raise ValueError("Decision must be yes or no")
        if category not in CATEGORIES and (keep == "yes" or category):
            raise ValueError("Select a valid category before accepting")
        fields, rows = self.read()
        matches = [row for row in rows if row["id"] == identifier]
        if len(matches) != 1:
            raise ValueError("Question ID not found in review CSV")
        matches[0].update(keep=keep, category=category, review_notes=notes)
        self.write(fields, rows)
        return rows

    def add_candidates(self, data_root: Path, annotations: Path, count: int) -> list[dict[str, str]]:
        if not 1 <= count <= 100:
            raise ValueError("Candidate count must be between 1 and 100")
        fields, rows = self.read()
        used_ids = {row["id"] for row in rows}
        used_events = {resolve_event_path(data_root, row["event_data"]) for row in rows}
        examples = load_eventgpt_examples(annotations)
        random.SystemRandom().shuffle(examples)
        added = []
        for example in examples:
            event_path = resolve_event_path(data_root, example.event_data)
            if example.id in used_ids or event_path in used_events:
                continue
            if not event_path.is_file():
                continue
            row = {field: "" for field in fields}
            row.update(id=example.id, event_data=example.event_data, question=example.question,
                       reference=example.answer)
            added.append(row)
            used_ids.add(example.id)
            used_events.add(event_path)
            if len(added) == count:
                break
        if len(added) != count:
            raise ValueError(f"Only {len(added)} additional distinct event streams are available")
        rows.extend(added)
        self.write(fields, rows)
        return rows

    def write(self, fields: list[str], rows: list[dict[str, str]]) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=self.path.parent,
                prefix=f".{self.path.name}.", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                os.fchmod(handle.fileno(), self.path.stat().st_mode & 0o777)
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def _event_images(path: Path) -> tuple[bytes, bytes]:
    events = load_event_stream(path)
    x, y, t, p = (events[key] for key in ("x", "y", "t", "p"))
    width, height = int(x.max()) + 1, int(y.max()) + 1
    scale = min(1.0, 768 / max(width, height))
    out_width, out_height = max(1, round(width * scale)), max(1, round(height * scale))
    x = np.minimum((x.astype(np.float64) * out_width / width).astype(np.int64), out_width - 1)
    y = np.minimum((y.astype(np.float64) * out_height / height).astype(np.int64), out_height - 1)
    bins = ((t.astype(np.float64) - float(t[0])) // 20_000).astype(np.int64)
    count = int(bins[-1]) + 1
    if count > 100:
        raise ValueError("Event stream exceeds 100 visualization windows")

    def render(selection: np.ndarray) -> Image.Image:
        image = np.full((out_height, out_width, 3), 255, dtype=np.uint8)
        indices = y[selection] * out_width + x[selection]
        _, reverse = np.unique(indices[::-1], return_index=True)
        last = len(indices) - 1 - reverse
        selected_polarity = p[selection][last]
        image[y[selection][last], x[selection][last]] = np.where(
            selected_polarity[:, None] == 0,
            np.array([0, 0, 255], dtype=np.uint8),
            np.array([255, 0, 0], dtype=np.uint8),
        )
        return Image.fromarray(image)

    whole = render(np.ones(len(t), dtype=bool))
    frames = [render(bins == frame) for frame in range(count)]
    png, gif = io.BytesIO(), io.BytesIO()
    whole.save(png, format="PNG")
    frames[0].save(gif, format="GIF", save_all=True, append_images=frames[1:],
                   duration=400, loop=0, disposal=2)
    return png.getvalue(), gif.getvalue()


def make_server(
    data_root: Path, review_file: Path, port: int = 8765, annotations: Path | None = None,
) -> HTTPServer:
    store = ReviewStore(review_file.resolve())
    token = secrets.token_urlsafe(32)
    annotations = annotations or data_root / "EventGPT_Instruction_Subset.json"

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status: int, content: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status: int, value: object) -> None:
            self.send_data(status, json.dumps(value).encode(), "application/json; charset=utf-8")

        def valid_host(self) -> bool:
            return self.headers.get("Host", "") in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }

        def do_GET(self) -> None:
            if not self.valid_host():
                self.send_json(403, {"error": "Invalid host"})
                return
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == "/":
                self.send_data(200, PAGE.replace("__TOKEN__", json.dumps(token)).encode(), "text/html; charset=utf-8")
                return
            supplied = self.headers.get("X-Review-Token") or query.get("token", [""])[0]
            if not secrets.compare_digest(supplied, token):
                self.send_json(403, {"error": "Invalid review token"})
                return
            try:
                _, rows = store.read()
                if parsed.path == "/rows":
                    self.send_json(200, {"rows": rows})
                elif parsed.path in {"/image", "/animation"}:
                    index = int(query.get("index", [""])[0])
                    if not 0 <= index < len(rows):
                        raise ValueError("Question index out of range")
                    path = resolve_event_path(data_root, rows[index]["event_data"])
                    png, gif = _event_images(path)
                    self.send_data(200, png if parsed.path == "/image" else gif,
                                   "image/png" if parsed.path == "/image" else "image/gif")
                else:
                    self.send_json(404, {"error": "Not found"})
            except (OSError, ValueError, IndexError, EOFError) as exc:
                print(f"Review error: {exc}", flush=True)
                self.send_json(400, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self.valid_host():
                self.send_json(403, {"error": "Invalid host"})
                return
            if self.path not in {"/decision", "/candidates"}:
                self.send_json(404, {"error": "Not found"})
                return
            supplied = self.headers.get("X-Review-Token", "")
            if not secrets.compare_digest(supplied, token):
                self.send_json(403, {"error": "Invalid review token"})
                return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected application/json")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Invalid request")
                if self.path == "/decision":
                    if any(not isinstance(data.get(key), str)
                           for key in ("id", "keep", "category", "review_notes")):
                        raise ValueError("Invalid review decision")
                    rows = store.decide(data["id"], data["keep"], data["category"], data["review_notes"])
                else:
                    count = data.get("count")
                    if isinstance(count, bool) or not isinstance(count, int):
                        raise ValueError("Candidate count must be an integer")
                    rows = store.add_candidates(data_root, annotations, count)
                self.send_json(200, {"rows": rows})
            except (OSError, ValueError) as exc:
                print(f"Review error: {exc}", flush=True)
                self.send_json(400, {"error": str(exc)})

    return HTTPServer(("127.0.0.1", port), Handler)


def run_review(args: Namespace) -> None:
    annotations = Path(args.annotations) if args.annotations else None
    server = make_server(Path(args.data_root), Path(args.input), args.port, annotations)
    print(f"Review {args.input} at http://127.0.0.1:{server.server_port}/", flush=True)
    print("Press Ctrl+C to stop. Decisions are saved immediately.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReview stopped.")
    finally:
        server.server_close()
