"""Where things live on disk (all under data/, which git ignores).

data/photos.jsonl                  one line per photo: id, source path, size, detected face
data/sets/<name>.txt               photo ids, one per line (e.g. golden)
data/stages/crop/<key>/<id>.png    the face crop the teacher sees; <id>_ref.png for the IP-Adapter
data/stages/gen/<key>/<id>_s<seed>.png / .json    the teacher's image, and its timing
data/stages/post/<key>/<id>_s<seed>.png           the target sprite
Each stage dir has params.json: the settings that made it.
"""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("data")
PHOTOS = ROOT / "photos.jsonl"
SETS = ROOT / "sets"
STAGES = ROOT / "stages"


@dataclass
class Photo:
    id: str
    src: str
    w: int
    h: int
    face: list[float] | None  # YuNet row: x, y, w, h, 5 landmarks (x, y), score

    @property
    def face_square(self):
        from .faces import face_square

        return face_square(self.face)


def load_photos() -> dict[str, Photo]:
    if not PHOTOS.exists():
        return {}
    out = {}
    for line in PHOTOS.read_text().splitlines():
        if line.strip():
            p = Photo(**json.loads(line))
            out[p.id] = p
    return out


def append_photos(photos: list[Photo]) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with PHOTOS.open("a") as f:
        for p in photos:
            f.write(json.dumps(p.__dict__) + "\n")


def read_set(name: str) -> list[str]:
    path = SETS / f"{name}.txt"
    if not path.exists():
        raise SystemExit(f"no set {name!r} (expected {path})")
    return [s.split("#")[0].strip() for s in path.read_text().splitlines() if s.split("#")[0].strip()]


def write_set(name: str, ids: list[str]) -> Path:
    SETS.mkdir(parents=True, exist_ok=True)
    path = SETS / f"{name}.txt"
    path.write_text("".join(f"{i}\n" for i in ids))
    return path


def list_sets() -> list[str]:
    return sorted(p.stem for p in SETS.glob("*.txt")) if SETS.exists() else []


def stage_dir(stage: str, key: str, params: dict | None = None) -> Path:
    d = STAGES / stage / key
    d.mkdir(parents=True, exist_ok=True)
    if params is not None and not (d / "params.json").exists():
        (d / "params.json").write_text(json.dumps(params, indent=2, sort_keys=True))
    return d
