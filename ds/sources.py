"""Download face photos from public datasets into data/sources/<source>/ for `ds ingest`.

Each source folder gets its images and a meta.jsonl (file, labels), and the source's license is
recorded in the photo registry. Skips files already there, so runs can be repeated or extended.

Sources:
  fairface   HuggingFaceM4/FairFace, CC BY 4.0. 98k Flickr photos of ordinary people, 448 px,
             labeled with age band, gender and race group (balanced by design).
             --split validation (10,954 photos, one ~240 MB file) or train (86,744, four files).
  ffhq       NVlabs FFHQ via marcosv/ffhq-dataset. 70k Flickr photos, 1024 px, varied ages,
             glasses, hats. Each photo keeps its own Flickr license (FFHQ's metadata, via
             student/FFHQ); only NVIDIA's compilation and metadata are CC BY-NC-SA 4.0.
             By default it samples only the 40,842 commercially usable photos (CC BY 2.0,
             public domain, CC0, US government work); --any-license includes CC BY-NC.
             Records license, author and photo URL (needed for credit), plus FFHQ-Aging's
             labels: age group, gender, glasses (NUS-SRI-2025/FFHQ-Aging-Dataset).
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
    "ffhq": "per photo (attrs: license, author, photo_url); compilation CC BY-NC-SA 4.0",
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

    def relabel(self, labels_for) -> None:
        """Rewrite every row's labels (e.g. after adding new ones); `ds ingest` picks them up."""
        self.meta.close()
        rows = [json.loads(l) for l in self.meta_path.read_text().splitlines() if l.strip()]
        self.meta_path.write_text("".join(json.dumps({"file": r["file"], "attrs": labels_for(r["file"])}) + "\n"
                                          for r in rows))
        self.meta = self.meta_path.open("a")
        print(f"relabeled {len(rows)} photos")

    def close(self) -> None:
        self.meta.close()
        print(f"{self.dir}: +{self.added} (total {len(self.known)})")


def fetch_fairface(args) -> None:
    import pyarrow.parquet as pq

    sink = Sink("fairface")
    for n, fname in enumerate(FAIRFACE_FILES[args.split]):
        t = pq.read_table(hf_hub_download("HuggingFaceM4/FairFace", fname, repo_type="dataset"))
        rows = range(t.num_rows)
        if args.limit:
            rows = sorted(random.Random(args.seed).sample(list(rows), min(args.limit, t.num_rows)))
        _fairface_rows(sink, t, args.split, n, rows)
    sink.close()


def _fairface_rows(sink: "Sink", table, split: str, file_n: int, rows) -> None:
    for i in rows:
        name = f"{split}_{file_n:05d}_{i:05d}.jpg"
        if sink.has(name):
            continue
        r = table.slice(i, 1).to_pylist()[0]
        sink.add(name, r["image"]["bytes"], {
            "age": FAIRFACE_AGE[r["age"]],
            "gender": FAIRFACE_GENDER[r["gender"]],
            "race": FAIRFACE_RACE[r["race"]],
        })


def fetch_files(source: str, files: list[str], attrs: dict[str, dict]) -> None:
    """Fetch exactly these files of a source (names as in its meta.jsonl): for `ds fetch`, which
    rebuilds data/ from the manifest on a fresh clone. attrs: labels per file, from the manifest."""
    sink = Sink(source)
    todo = [f for f in files if not sink.has(f)]
    if source == "fairface":
        import pyarrow.parquet as pq

        by_file: dict[tuple[str, int], list[int]] = {}
        for f in todo:  # validation_00000_04416.jpg: split, parquet file, row
            split, file_n, row = f[:-4].rsplit("_", 2)
            by_file.setdefault((split, int(file_n)), []).append(int(row))
        for (split, file_n), rows in sorted(by_file.items()):
            fname = FAIRFACE_FILES[split][file_n]
            t = pq.read_table(hf_hub_download("HuggingFaceM4/FairFace", fname, repo_type="dataset"))
            _fairface_rows(sink, t, split, file_n, sorted(rows))
    elif source == "ffhq":
        for n, f in enumerate(todo, 1):
            _ffhq_one(sink, int(f[:5]), attrs.get(f, {}))
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}")
    else:
        raise SystemExit(f"can't fetch single files of {source}")
    sink.close()


def _ffhq_one(sink: "Sink", k: int, labels: dict) -> None:
    path = hf_hub_download("marcosv/ffhq-dataset", f"Part{k // 10000 + 1}/{k:05d}.png", repo_type="dataset")
    # Re-encode as JPEG (q95): a third of the size, and the teacher sees 512 px anyway. The bytes
    # can differ between JPEG library versions, so ids come from the manifest, not this file.
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=95)
    sink.add(f"{k:05d}.jpg", buf.getvalue(), labels)


# Flickr licenses that allow commercial use (with credit, for CC BY).
FFHQ_OPEN = {"Attribution License", "Public Domain Mark", "Public Domain Dedication (CC0)",
             "United States Government Work"}
# FFHQ-Aging's age groups, renamed to FairFace's bands where they line up, so age3 works.
FFHQ_AGE = {"0-2": "0-2", "3-6": "3-9", "7-9": "3-9", "10-14": "10-19", "15-19": "10-19",
            "20-29": "20-29", "30-39": "30-39", "40-49": "40-49", "50-69": "50-69", "70-120": "70+"}


def ffhq_labels() -> dict[int, dict]:
    """Per FFHQ id: license and credit (FFHQ metadata) and age, gender, glasses (FFHQ-Aging)."""
    import csv

    meta = json.load(open(hf_hub_download("student/FFHQ", "ffhq-dataset-v1.json", repo_type="dataset")))
    aging = hf_hub_download("NUS-SRI-2025/FFHQ-Aging-Dataset", "labels/ffhq_aging_labels.csv",
                            repo_type="dataset")
    ages = {int(r["image_number"]): r for r in csv.DictReader(open(aging))}
    out = {}
    for k, v in meta.items():
        m, a = v["metadata"], ages.get(int(k), {})
        out[int(k)] = {"license": m["license"], "author": m["author"], "photo_url": m["photo_url"],
                       "age": FFHQ_AGE.get(a.get("age_group", ""), ""), "gender": a.get("gender", ""),
                       "glasses": a.get("glasses", "")}
    return out


def fetch_ffhq(args) -> None:
    labels = ffhq_labels()
    pool = sorted(k for k, v in labels.items() if args.any_license or v["license"] in FFHQ_OPEN)
    print(f"sampling from {len(pool)} photos ({'any license' if args.any_license else 'commercially usable'})")
    sink = Sink("ffhq")
    if args.relabel:  # rewrite meta.jsonl for the photos already here, then go on
        sink.relabel(lambda name: labels[int(name[:5])])
    picks = random.Random(args.seed).sample(pool, min(args.count, len(pool)))
    for n, k in enumerate(picks, 1):
        if not sink.has(f"{k:05d}.jpg"):
            _ffhq_one(sink, k, labels[k])
        if n % 50 == 0:
            print(f"  {n}/{len(picks)}")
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
    s.add_argument("--any-license", action="store_true", help="include CC BY-NC photos")
    s.add_argument("--relabel", action="store_true", help="refresh labels of photos already fetched")
    s.set_defaults(fn=fetch_ffhq)
    s = sub.add_parser("p2a")
    s.add_argument("--shards", type=int, nargs="+", default=[0])
    s.set_defaults(fn=fetch_p2a)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
