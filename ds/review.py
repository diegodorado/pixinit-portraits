"""Human review: a local web page to pick the best candidate per photo, or reject them all.

    ds review RECIPE --set NAME [--port 8765]

Verdicts, per photo and teacher key:
  pick     one candidate, with a grade: great | good | usable
  reject   none of the candidates is good enough (reasons say why)
  exclude  remove the photo from the dataset, for every recipe; `ds run` skips it from then on

Decisions are appended to reviews/decisions.jsonl (tracked in git: ids, keys and verdicts only,
no images). The latest decision for a (photo, teacher key) wins, so changing your mind is just
deciding again; a later pick or reject for that photo also lifts an exclusion.
"""

import io
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image

from . import recipe as rc
from . import store

DECISIONS = Path("reviews/decisions.jsonl")
PAGE = Path(__file__).with_name("review.html")

VERDICTS = {"pick", "reject", "exclude"}
GRADES = ("great", "good", "usable")
REASONS = {"likeness", "aligned", "invented", "messy", "knit", "color", "style"}

# Knitting: stitches are 1.5x taller than wide, so a square picture has 2/3 as many rows.
KNIT_ROWS = 2 / 3
KNIT_YARNS = 4

_lock = threading.Lock()


def load_decisions() -> list[dict]:
    if not DECISIONS.exists():
        return []
    return [json.loads(l) for l in DECISIONS.read_text().splitlines() if l.strip()]


def excluded(decisions: list[dict] | None = None) -> set[str]:
    """Photo ids removed from the dataset: their latest decision anywhere is "exclude"."""
    last: dict[str, str] = {}
    for d in load_decisions() if decisions is None else decisions:
        last[d["photo"]] = d["verdict"]
    return {p for p, v in last.items() if v == "exclude"}


def latest(decisions: list[dict], gen_key: str) -> tuple[dict[str, dict], set[str]]:
    """(photo id -> latest decision for this teacher key, excluded photo ids)."""
    by_photo = {d["photo"]: d for d in decisions if d.get("gen") == gen_key}
    return by_photo, excluded(decisions)


def knit_preview(sprite: Image.Image) -> bytes:
    """A rough 4-yarn look: rows reduced for the stitch shape, then 4 colors by k-means.

    Shown stretched back to square, the way the knitted piece looks. (pixinit's own palette and
    dither pipeline will replace this.)
    """
    w, h = sprite.size
    small = np.array(sprite.convert("RGB").resize((w, round(h * KNIT_ROWS)), Image.Resampling.BOX))
    px = small.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(px, KNIT_YARNS, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    out = np.clip(centers[labels.flatten()], 0, 255).astype(np.uint8).reshape(small.shape)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return buf.getvalue()


class Review:
    def __init__(self, r: rc.Recipe, set_name: str):
        self.r = r
        self.set_name = set_name
        self.photos = store.load_photos()
        self.ids = store.read_set(set_name)
        self.id_set = set(self.ids)
        self.crop_d = store.STAGES / "crop" / r.crop_key()
        self.gen_d = store.STAGES / "gen" / r.gen_key()
        self.post_d = store.STAGES / "post" / r.post_key()
        self._knit: dict[tuple[str, int], bytes] = {}

    def items(self) -> dict:
        by_photo, bad = latest(load_decisions(), self.r.gen_key())
        out = []
        for pid in self.ids:
            seeds = [s for s in self.r.seeds if (self.post_d / f"{pid}_s{s}.png").exists()]
            d = by_photo.get(pid)
            out.append({
                "photo": pid,
                "source": self.photos[pid].source,
                "seeds": seeds,
                "decision": d and {k: d.get(k) for k in ("verdict", "seed", "grade", "reasons", "note")},
                "excluded": pid in bad,
            })
        return {"recipe": self.r.name, "set": self.set_name, "gen": self.r.gen_key(),
                "post": self.r.post_key(), "all_seeds": self.r.seeds, "items": out}

    def image(self, kind: str, pid: str, seed: int | None) -> bytes | None:
        if pid not in self.id_set:
            return None
        if kind == "crop":
            path = self.crop_d / f"{pid}.png"
        elif kind in ("sprite", "teacher", "knit") and seed in self.r.seeds:
            if kind == "knit":
                key = (pid, seed)
                if key not in self._knit:
                    path = self.post_d / f"{pid}_s{seed}.png"
                    if not path.exists():
                        return None
                    self._knit[key] = knit_preview(Image.open(path))
                return self._knit[key]
            path = (self.post_d if kind == "sprite" else self.gen_d) / f"{pid}_s{seed}.png"
        else:
            return None
        return path.read_bytes() if path.exists() else None

    def decide(self, body: dict) -> dict:
        pid, verdict = body.get("photo"), body.get("verdict")
        if pid not in self.id_set or verdict not in VERDICTS:
            raise ValueError("bad photo or verdict")
        seed = body.get("seed")
        if verdict == "pick" and seed not in self.r.seeds:
            raise ValueError("pick needs one of the recipe's seeds")
        grade = body.get("grade")
        if verdict == "pick" and grade not in GRADES:
            raise ValueError(f"pick needs a grade: {GRADES}")
        reasons = [x for x in body.get("reasons", []) if x in REASONS]
        rec = {
            "photo": pid, "verdict": verdict, "seed": seed if verdict == "pick" else None,
            "grade": grade if verdict == "pick" else None,
            "reasons": reasons, "note": str(body.get("note", ""))[:500],
            "recipe": self.r.name, "gen": self.r.gen_key(), "post": self.r.post_key(),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with _lock:
            DECISIONS.parent.mkdir(parents=True, exist_ok=True)
            with DECISIONS.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


def make_handler(rv: Review):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=HTTPStatus.OK):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            parts = urlparse(self.path).path.strip("/").split("/")
            if parts == [""]:
                return self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            if parts == ["api", "items"]:
                return self._json(rv.items())
            # /img/<kind>/<photo>[/<seed>]
            if len(parts) in (3, 4) and parts[0] == "img":
                seed = int(parts[3]) if len(parts) == 4 and parts[3].isdigit() else None
                data = rv.image(parts[1], parts[2], seed)
                if data is not None:
                    return self._send(HTTPStatus.OK, data, "image/png")
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/decision":
                return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                rec = rv.decide(json.loads(self.rfile.read(n)))
            except (ValueError, json.JSONDecodeError) as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            self._json(rec)

    return H


def serve(r: rc.Recipe, set_name: str, port: int, open_browser: bool) -> None:
    rv = Review(r, set_name)
    items = rv.items()["items"]
    ready = sum(bool(i["seeds"]) for i in items)
    done = sum(bool(i["decision"]) for i in items)
    if not ready:
        raise SystemExit(f"nothing generated yet for {r.name} on {set_name}: ds run {r.name} --set {set_name}")
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(rv))
    url = f"http://127.0.0.1:{port}/"
    print(f"review {r.name} on {set_name}: {ready} photos ready, {done} decided -> {url}  (Ctrl-C to stop)")
    print(f"decisions: {DECISIONS}")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
