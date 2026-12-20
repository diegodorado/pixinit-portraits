"""Human review: a local web page to pick the best candidate per photo, or reject them all.

    ds review RECIPE --set NAME [--port 8765]

Verdicts, per photo and teacher key:
  pick     the best candidate (its seed)
  reject   none of the candidates is good enough, with an optional reason:
           style (not pixel art, a photo copy) or likeness (not the same person)
  exclude  remove the photo from the dataset, for every recipe; `ds run` skips it from then on;
           optional reason: lighting (backlit, blown out, too dark)

Decisions are appended to reviews/decisions.jsonl (tracked in git: ids, keys and verdicts only,
no images). The latest decision for a (photo, teacher key) wins, so changing your mind is just
deciding again; a later pick or reject for that photo also lifts an exclusion.
"""

import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import recipe as rc
from . import store

DECISIONS = Path("reviews/decisions.jsonl")
# Single drawings Claude's screen took out (added glasses, a mustache the person doesn't have...):
# hidden from the review page. Kept apart from decisions, which are per photo.
DROPS = Path("reviews/drops.jsonl")
PAGE = Path(__file__).with_name("review.html")

VERDICTS = {"pick", "reject", "exclude"}
REASONS = {"reject": {"style", "likeness"},  # why a reject; none means another reason
           "exclude": {"lighting"}}  # why a photo was removed; none means another reason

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


def dropped(gen_key: str) -> dict[str, set[int]]:
    """photo id -> seeds whose drawing was dropped, for this teacher key."""
    out: dict[str, set[int]] = {}
    if DROPS.exists():
        for l in DROPS.read_text().splitlines():
            if l.strip() and (d := json.loads(l))["gen"] == gen_key:
                out.setdefault(d["photo"], set()).add(d["seed"])
    return out


def latest(decisions: list[dict], gen_key: str) -> tuple[dict[str, dict], set[str]]:
    """(photo id -> latest decision for this teacher key, excluded photo ids)."""
    by_photo = {d["photo"]: d for d in decisions if d.get("gen") == gen_key}
    return by_photo, excluded(decisions)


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

    def items(self) -> dict:
        by_photo, bad = latest(load_decisions(), self.r.gen_key())
        drops = dropped(self.r.gen_key())
        out = []
        for pid in self.ids:
            seeds = [s for s in self.r.seeds if (self.post_d / f"{pid}_s{s}.png").exists()
                     and s not in drops.get(pid, ())]
            d = by_photo.get(pid)
            out.append({
                "photo": pid,
                "source": self.photos[pid].source,
                "seeds": seeds,
                "decision": d and {k: d.get(k) for k in ("verdict", "seed", "reason")},
                "excluded": pid in bad,
            })
        return {"recipe": self.r.name, "set": self.set_name, "gen": self.r.gen_key(),
                "post": self.r.post_key(), "all_seeds": self.r.seeds, "items": out}

    def finish(self) -> None:
        """The reviewer pressed Enter on the last-chance list. Print one line, so whoever runs the
        review (a person or an agent watching the log) knows to go on."""
        items = [i for i in self.items()["items"] if i["seeds"]]
        if not all(i["decision"] or i["excluded"] for i in items):
            raise ValueError("some photos are still undecided")
        print(f"REVIEW FINISHED: {self.r.name} on {self.set_name}, {len(items)} photos decided", flush=True)

    def image(self, kind: str, pid: str, seed: int | None) -> bytes | None:
        if pid not in self.id_set:
            return None
        if kind == "crop":
            path = self.crop_d / f"{pid}.png"
        elif kind == "photo":  # the crop before the cutout (recipes with a bg)
            path = self.crop_d / f"{pid}_photo.png"
        elif kind in ("drawing", "sprite") and seed in self.r.seeds:
            path = (self.gen_d if kind == "drawing" else self.post_d) / f"{pid}_s{seed}.png"
        else:
            return None
        return path.read_bytes() if path.exists() else None

    def decide(self, body: dict) -> dict:
        pid, verdict = body.get("photo"), body.get("verdict")
        if pid not in self.id_set or verdict not in VERDICTS:
            raise ValueError("bad photo or verdict")
        seed = body.get("seed")
        reason = body.get("reason")
        if reason is not None and reason not in REASONS.get(verdict, ()):
            raise ValueError(f"reasons: {', '.join(f'{v} {sorted(r)}' for v, r in REASONS.items())}")
        if verdict == "pick" and seed not in self.r.seeds:
            raise ValueError("pick needs one of the recipe's seeds")
        rec = {
            "photo": pid, "verdict": verdict, "seed": seed if verdict == "pick" else None,
            **({"reason": reason} if reason else {}),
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
            path = urlparse(self.path).path
            if path not in ("/api/decision", "/api/finish"):
                return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                if path == "/api/finish":
                    rv.finish()
                    return self._json({"ok": True})
                rec = rv.decide(json.loads(body))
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
