"""Download portraits from murali1729S/portrait_2_avatar (CC BY-NC 4.0) for local testing.

The dataset has 18 parquet shards (~480 MB, ~400 portraits each). Only `input_image`
(the photo) is kept; duplicates are skipped across runs. Requires pyarrow (dev dependency):

    uv run fetch_portraits.py --shards 0 1
"""

import argparse
import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "murali1729S/portrait_2_avatar"
NUM_SHARDS = 18


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, nargs="+", default=[0], help=f"shard numbers 0-{NUM_SHARDS - 1}")
    ap.add_argument("-o", "--out", type=Path, default=Path("data/portraits"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    existing = sorted(args.out.glob("*.jpg"))
    seen = {hashlib.sha1(p.read_bytes()).hexdigest() for p in existing}
    n = len(existing)

    for shard in args.shards:
        f = hf_hub_download(REPO, f"data/train-{shard:05d}-of-{NUM_SHARDS:05d}.parquet", repo_type="dataset")
        added = 0
        for row in pq.read_table(f, columns=["input_image"]).to_pylist():
            img = Image.open(io.BytesIO(row["input_image"]["bytes"])).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=95)
            h = hashlib.sha1(buf.getvalue()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            (args.out / f"{n:04d}.jpg").write_bytes(buf.getvalue())
            n += 1
            added += 1
        print(f"shard {shard}: +{added} (total {n})")


if __name__ == "__main__":
    main()
