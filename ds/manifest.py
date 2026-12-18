"""The photo manifest and credits: what lets a fresh clone rebuild data/ with the same photo ids.

manifest.jsonl (in git) has one row per photo that can be fetched again: its id, source, file
name, whether it allows commercial use, and its labels (license, author and photo URL for FFHQ).
No images: they stay out of git and come back with `ds fetch`.

Ids are pinned here. A photo's id starts as the sha1 of its file, but FFHQ photos are re-encoded
to JPEG on download, and another JPEG library can write other bytes: the manifest keeps the id
that the sets and review decisions use.

CREDITS.md (in git) credits the photographers of every commercially usable photo listed.

Not listed: the celebrity set (p2a), whose files can't be fetched again by name and which isn't
used for training.
"""

import json
from pathlib import Path

from . import store

MANIFEST = Path("manifest.jsonl")
CREDITS = Path("CREDITS.md")
FETCHABLE = {"fairface", "ffhq"}

# Licenses that allow commercial use: whole sources, and Flickr licenses of single photos.
COMMERCIAL_SOURCES = {"fairface"}
COMMERCIAL_LICENSES = {"Attribution License", "Public Domain Mark", "Public Domain Dedication (CC0)",
                       "United States Government Work"}
LICENSE_URLS = {
    "Attribution License": ("CC BY 2.0", "https://creativecommons.org/licenses/by/2.0/"),
    "Public Domain Mark": ("Public Domain Mark 1.0", "https://creativecommons.org/publicdomain/mark/1.0/"),
    "Public Domain Dedication (CC0)": ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "United States Government Work": ("US Government Work", "https://www.usa.gov/government-works"),
}


def use(p: store.Photo) -> str:
    ok = p.source in COMMERCIAL_SOURCES or p.attrs.get("license") in COMMERCIAL_LICENSES
    return "commercial" if ok else "noncommercial"


def load() -> list[dict]:
    if not MANIFEST.exists():
        return []
    return [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]


def pinned_ids() -> dict[str, str]:
    """data/sources/<source>/<file> -> photo id."""
    return {str(store.SOURCES / r["source"] / r["file"]): r["id"] for r in load()}


def write(photos: dict[str, store.Photo]) -> int:
    """Add or update the registry's photos. Rows of photos not fetched on this machine stay:
    a partial `ds fetch` must not shrink the manifest. Remove a photo by deleting its row."""
    merged = {(r["source"], r["file"]): r for r in load()}
    for p in photos.values():
        if p.source in FETCHABLE:
            merged[(p.source, Path(p.src).name)] = {
                "id": p.id, "source": p.source, "file": Path(p.src).name, "use": use(p), "attrs": p.attrs}
    rows = list(merged.values())
    rows.sort(key=lambda r: (r["source"], r["file"]))
    MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    _write_credits(rows)
    return len(rows)


def _md(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ").strip() or "unknown"


def _write_credits(rows: list[dict]) -> None:
    ffhq = [r for r in rows if r["source"] == "ffhq" and r["use"] == "commercial"]
    n_ff = sum(r["source"] == "fairface" for r in rows)
    lines = [
        "# Photo credits",
        "",
        "The face photos this project uses come from public datasets. The photos are not in this",
        "repository: `manifest.jsonl` lists them and `ds fetch` downloads them. Only photos that",
        "allow commercial use are used for training (`use: commercial` in the manifest).",
        "",
        "Changes to every photo: cropped and aligned by the dataset's authors, re-encoded, then",
        "cropped around the face and resized by this project, and redrawn as pixel art.",
        "",
        "**If you are in one of these photos and want it removed, please open an issue.** It will",
        "be removed from the manifest and from any dataset built from it.",
        "",
        "## FairFace",
        "",
        f"{n_ff} photos from [FairFace](https://github.com/joojs/fairface) (Kärkkäinen and Joo, 2021),",
        "via [HuggingFaceM4/FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace),",
        "licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
        "",
        "## FFHQ",
        "",
        f"{len(ffhq)} photos from [FFHQ](https://github.com/NVlabs/ffhq-dataset) (Karras, Laine and",
        "Aila, NVIDIA, 2019), each under its photographer's own license as published on Flickr. Only",
        "photos under CC BY 2.0, public domain, CC0 or as US government works are listed and used.",
        "",
        "| File | Photographer | License | Original photo |",
        "|---|---|---|---|",
    ]
    for r in ffhq:
        a = r["attrs"]
        name, url = LICENSE_URLS.get(a.get("license", ""), (a.get("license", "?"), ""))
        lic = f"[{name}]({url})" if url else name
        lines.append(f"| {r['file']} | {_md(a.get('author', ''))} | {lic} | {a.get('photo_url', '')} |")
    CREDITS.write_text("\n".join(lines) + "\n")
