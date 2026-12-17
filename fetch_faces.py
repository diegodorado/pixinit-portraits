"""Download face photos from public datasets into data/sources/<source>/ for `ds ingest`.

Each source folder gets its images and a meta.jsonl (file, labels), and the source's license is
recorded in the photo registry. Skips files already there, so runs can be repeated or extended.

Sources:
  fairface   HuggingFaceM4/FairFace, CC BY 4.0. 98k Flickr photos of ordinary people, 448 px,
             labeled with age band, gender and race group (balanced by design).
             --split validation (10,954 photos, one ~240 MB file) or train (86,744, four files).
  ffhq       NVlabs FFHQ via marcosv/ffhq-dataset. 70k Flickr photos, 1024 px, varied ages,
             glasses, hats. Dataset license CC BY-NC-SA 4.0 (non-commercial). Random sample.
  p2a        murali1729S/portrait_2_avatar, CC BY-NC 4.0. Celebrity photos (CelebA-HQ-like).

    uv run fetch_faces.py fairface --split validation
    uv run fetch_faces.py ffhq --count 300
    uv run fetch_faces.py p2a --shards 0 6 12
"""

import argparse
import hashlib
import io
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path("data/sources")

LICENSES = {
    "fairface": "CC BY 4.0",
    "ffhq": "CC BY-NC-SA 4.0 (dataset); images individually CC/public domain",
    "p2a": "CC BY-NC 4.0",
}

FAIRFACE_AGE = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
FAIRFACE_GENDER = ["male", "female"]
FAIRFACE_RACE = ["East Asian", "Indian", "Black", "White", "Middle Eastern", "Latino_Hispanic", "Southeast Asian"]
FAIRFACE_FILES = {
    "validation": ["1.25/validation-00000-of-00001-09e3e67bb00ab4ec.parquet"],
    "train": [
        "1.25/train-00000-of-00004-e715178553977907.parquet",
        "1.25/train-00001-of-00004-f38b58e3987f3fbf.parquet",
        "1.25/train-00002-of-00004-239e931aa9c3b3e6.parquet",
        "1.25/train-00003-of-00004-847c279691a19548.parquet",
    ],
}


class Sink:
    """Writes images and meta.jsonl for one source, skipping what's already there."""

    def __init__(self, source: str):
        self.dir = ROOT / source
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "meta.jsonl"
        self.known = set()
        if self.meta_path.exists():
            self.known = {json.loads(l)["file"] for l in self.meta_path.read_text().splitlines() if l.strip()}
        self.meta = self.meta_path.open("a")
        self.added = 0

    def has(self, name: str) -> bool:
        return name in self.known

    def add(self, name: str, data: bytes, attrs: dict) -> None:
        (self.dir / name).write_bytes(data)
        self.meta.write(json.dumps({"file": name, "attrs": attrs}) + "\n")
        self.known.add(name)
        self.added += 1

    def close(self) -> None:
        self.meta.close()
        print(f"{self.dir}: +{self.added} (total {len(self.known)})")


def fetch_fairface(args) -> None:
    import pyarrow.parquet as pq

    sink = Sink("fairface")
    for fname in FAIRFACE_FILES[args.split]:
        f = hf_hub_download("HuggingFaceM4/FairFace", fname, repo_type="dataset")
        t = pq.read_table(f)
        rows = range(t.num_rows)
        if args.limit:
            rows = sorted(random.Random(args.seed).sample(list(rows), min(args.limit, t.num_rows)))
        for i in rows:
            name = f"{args.split}_{Path(fname).stem.split('-')[1]}_{i:05d}.jpg"
            if sink.has(name):
                continue
            r = t.slice(i, 1).to_pylist()[0]
            sink.add(name, r["image"]["bytes"], {
                "age": FAIRFACE_AGE[r["age"]],
                "gender": FAIRFACE_GENDER[r["gender"]],
                "race": FAIRFACE_RACE[r["race"]],
            })
    sink.close()


def fetch_ffhq(args) -> None:
    sink = Sink("ffhq")
    picks = random.Random(args.seed).sample(range(70000), args.count)
    for n, k in enumerate(picks, 1):
        name = f"{k:05d}.jpg"
        if sink.has(name):
            continue
        path = hf_hub_download("marcosv/ffhq-dataset", f"Part{k // 10000 + 1}/{k:05d}.png", repo_type="dataset")
        # Re-encode as JPEG (q95): a third of the size, and the teacher sees 512 px anyway.
        buf = io.BytesIO()
        Image.open(path).convert("RGB").save(buf, "JPEG", quality=95)
        sink.add(name, buf.getvalue(), {})
        if n % 50 == 0:
            print(f"  {n}/{args.count}")
    sink.close()


def fetch_p2a(args) -> None:
    import pyarrow.parquet as pq

    sink = Sink("p2a")
    seen = set()
    for shard in args.shards:
        f = hf_hub_download("murali1729S/portrait_2_avatar", f"data/train-{shard:05d}-of-00018.parquet",
                            repo_type="dataset")
        for i, row in enumerate(pq.read_table(f, columns=["input_image"]).to_pylist()):
            name = f"{shard:02d}_{i:04d}.jpg"
            if sink.has(name):
                continue
            img = Image.open(io.BytesIO(row["input_image"]["bytes"])).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=95)
            h = hashlib.sha1(buf.getvalue()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            sink.add(name, buf.getvalue(), {})
    sink.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)
    s = sub.add_parser("fairface")
    s.add_argument("--split", choices=list(FAIRFACE_FILES), default="validation")
    s.add_argument("--limit", type=int, help="random sample of N per file")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=fetch_fairface)
    s = sub.add_parser("ffhq")
    s.add_argument("--count", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=fetch_ffhq)
    s = sub.add_parser("p2a")
    s.add_argument("--shards", type=int, nargs="+", default=[0])
    s.set_defaults(fn=fetch_p2a)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
