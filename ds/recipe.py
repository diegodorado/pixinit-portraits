"""Recipes: versioned settings for a run, one TOML file each (recipes/*.toml).

    seeds = [1, 2, 3, 4]
    [crop]    zoom, ref_zoom
    [teacher] TeacherParams fields
    [post]    px, colors

Each stage's outputs are stored under a hash of only the settings it depends on (its own
section and the sections before it), so changing [post] reuses the teacher's images, and
adding seeds reuses the ones already made.
"""

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .teacher import BACKENDS, TeacherParams


@dataclass
class CropParams:
    zoom: float = 1.9  # main crop: face size x zoom
    ref_zoom: float = 1.2  # tight crop for the IP-Adapter
    ref_size: int = 224
    # Background: "" keeps the photo's; a color like "#808080" puts the person (matte.py) on it,
    # so the teacher draws a flat background. The untouched crop is kept as <id>_photo.png.
    bg: str = ""


@dataclass
class PostParams:
    px: int = 128
    colors: int = 8
    # With a [crop] bg: pixels well outside the person become exactly that color, one of `colors`.
    bg_lock: bool = True


@dataclass
class Recipe:
    name: str
    seeds: list[int] = field(default_factory=lambda: [42])
    crop: CropParams = field(default_factory=CropParams)
    teacher: TeacherParams = field(default_factory=TeacherParams)
    post: PostParams = field(default_factory=PostParams)

    @property
    def crop_size(self) -> int:
        return BACKENDS[self.teacher.backend].size

    # Stage keys. The crop size comes from the backend, so it is part of the crop key.
    def crop_key(self) -> str:
        return _hash({"crop": _drop_empty(asdict(self.crop), "bg"), "size": self.crop_size})

    def gen_key(self) -> str:
        t = asdict(self.teacher)
        if not t["labels"]:
            del t["labels"]  # keeps the keys of recipes from before the field existed
        return _hash({"crop": self.crop_key(), "teacher": t})

    def post_key(self) -> str:
        post = asdict(self.post)
        if not self.crop.bg:
            del post["bg_lock"]  # only means something with a bg; keeps older keys
        return _hash({"gen": self.gen_key(), "post": post})


def _drop_empty(d: dict, *keys: str) -> dict:
    """Leave out new settings still at their empty default, so older recipes keep their keys."""
    return {k: v for k, v in d.items() if not (k in keys and not v)}


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]


def _section(cls, data: dict, where: str):
    names = {f.name for f in fields(cls)}
    if unknown := set(data) - names:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}; known: {sorted(names)}")
    return cls(**data)


def load(path: Path) -> Recipe:
    data = tomllib.loads(path.read_text())
    known = {"seeds", "crop", "teacher", "post"}
    if unknown := set(data) - known:
        raise ValueError(f"{path}: unknown top-level keys {sorted(unknown)}")
    r = Recipe(
        name=path.stem,
        seeds=list(data.get("seeds", [42])),
        crop=_section(CropParams, data.get("crop", {}), f"{path} [crop]"),
        teacher=_section(TeacherParams, data.get("teacher", {}), f"{path} [teacher]"),
        post=_section(PostParams, data.get("post", {}), f"{path} [post]"),
    )
    if r.teacher.backend not in BACKENDS:
        raise ValueError(f"{path}: unknown backend {r.teacher.backend!r}")
    return r


def resolve(name_or_path: str) -> Path:
    """'v1' -> recipes/v1.toml; a path is used as is."""
    p = Path(name_or_path)
    if p.suffix == ".toml" or p.exists():
        return p
    return Path("recipes") / f"{name_or_path}.toml"
