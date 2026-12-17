"""ds: the dataset factory's command line.

  ds ingest [--src data/portraits]        register new photos, detect faces
  ds set NAME --random N | --add ID...    make or edit a photo set (e.g. golden)
  ds sets                                 list sets
  ds sheet NAME                           contact sheet of a set, labeled with ids
  ds run RECIPE --set NAME                crop -> teacher -> post, skipping what's cached
  ds compare RECIPE [RECIPE...] --set NAME    side by side: photo | each recipe's sprites
"""

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from . import recipe as rc
from . import store
from .faces import best_face, crop_face, detect_faces
from .post import quantize

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# ---------------------------------------------------------------- ingest

def cmd_ingest(args) -> None:
    photos = store.load_photos()
    known_src = {p.src for p in photos.values()}
    files = sorted(f for f in Path(args.src).rglob("*") if f.suffix.lower() in IMAGE_EXTS)
    new, no_face = [], 0
    for f in files:
        if str(f) in known_src:
            continue
        data = f.read_bytes()
        pid = hashlib.sha1(data).hexdigest()[:12]
        if pid in photos:
            continue
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip (unreadable): {f}")
            continue
        row = best_face(detect_faces(img))
        no_face += row is None
        p = store.Photo(id=pid, src=str(f), w=img.shape[1], h=img.shape[0],
                        face=None if row is None else [round(float(v), 2) for v in row])
        photos[pid] = p
        new.append(p)
    store.append_photos(new)
    print(f"ingested {len(new)} new photos ({no_face} without a face); {len(photos)} total")


# ---------------------------------------------------------------- sets

def cmd_set(args) -> None:
    photos = store.load_photos()
    path = store.SETS / f"{args.name}.txt"
    ids = store.read_set(args.name) if path.exists() else []
    if args.random:
        pool = store.read_set(args.source) if args.source else [p.id for p in photos.values() if p.face]
        pool = [i for i in pool if i not in ids]
        ids += random.Random(args.seed).sample(pool, min(args.random, len(pool)))
    for i in args.add or []:
        if i not in photos:
            sys.exit(f"unknown photo id {i!r}")
        if i not in ids:
            ids.append(i)
    if args.remove:
        ids = [i for i in ids if i not in set(args.remove)]
    print(f"{store.write_set(args.name, ids)}: {len(ids)} photos")


def cmd_sets(args) -> None:
    for name in store.list_sets():
        print(f"{name}\t{len(store.read_set(name))}")


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def cmd_sheet(args) -> None:
    photos = store.load_photos()
    ids = store.read_set(args.name)
    c, cols = args.cell, args.cols
    rows = (len(ids) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * c, rows * c), "white")
    draw, font = ImageDraw.Draw(sheet), _font(14)
    for n, pid in enumerate(ids):
        p = photos[pid]
        img = cv2.imread(p.src)
        tile = Image.fromarray(crop_face(img, p.face_square, c, zoom=2.2))
        x, y = (n % cols) * c, (n // cols) * c
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + 110, y + 18), fill="black")
        draw.text((x + 3, y + 1), f"{n} {pid[:8]}", fill="white", font=font)
    out = Path(args.out or f"out/sheets/{args.name}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out)


# ---------------------------------------------------------------- run

def cmd_run(args) -> None:
    r = rc.load(rc.resolve(args.recipe))
    if args.seeds:
        r.seeds = args.seeds
    photos = store.load_photos()
    ids = store.read_set(args.set)
    if args.limit:
        ids = ids[: args.limit]

    crop_d = store.stage_dir("crop", r.crop_key(), {"crop": asdict(r.crop), "size": r.crop_size})
    gen_d = store.stage_dir("gen", r.gen_key(), {"crop": r.crop_key(), "teacher": asdict(r.teacher)})
    post_d = store.stage_dir("post", r.post_key(), {"gen": r.gen_key(), "post": asdict(r.post)})
    print(f"recipe {r.name}: crop {r.crop_key()}  gen {r.gen_key()}  post {r.post_key()}")

    teacher = None
    made = cached = 0
    t_gen = 0.0
    for n, pid in enumerate(ids, 1):
        p = photos[pid]
        # crop
        crop_png, ref_png = crop_d / f"{pid}.png", crop_d / f"{pid}_ref.png"
        if not crop_png.exists():
            img = cv2.imread(p.src)
            Image.fromarray(crop_face(img, p.face_square, r.crop_size, r.crop.zoom)).save(crop_png)
            Image.fromarray(crop_face(img, p.face_square, r.crop.ref_size, r.crop.ref_zoom)).save(ref_png)
        crop = ref = None
        for seed in r.seeds:
            gen_png = gen_d / f"{pid}_s{seed}.png"
            post_png = post_d / f"{pid}_s{seed}.png"
            # teacher
            if not gen_png.exists():
                if teacher is None:
                    from .teacher import Teacher

                    t0 = time.perf_counter()
                    teacher = Teacher(r.teacher)
                    print(f"teacher loaded in {time.perf_counter() - t0:.1f}s on {teacher.device}")
                if crop is None:
                    import numpy as np

                    crop = np.array(Image.open(crop_png).convert("RGB"))
                    ref = np.array(Image.open(ref_png).convert("RGB"))
                t0 = time.perf_counter()
                out = teacher.generate(crop, ref, seed)
                dt = time.perf_counter() - t0
                t_gen += dt
                out.save(gen_png)
                (gen_d / f"{pid}_s{seed}.json").write_text(
                    json.dumps({"seconds": round(dt, 2), "device": teacher.device}))
                made += 1
                print(f"[{n}/{len(ids)}] {pid} s{seed}: {dt:.1f}s")
            else:
                cached += 1
            # post
            if not post_png.exists():
                quantize(Image.open(gen_png), r.post.px, r.post.colors).save(post_png)
    if teacher is not None:
        teacher.close()
    avg = f", {t_gen / made:.1f}s each" if made else ""
    print(f"done: {made} generated{avg}, {cached} cached")


# ---------------------------------------------------------------- compare

def cmd_compare(args) -> None:
    recipes = [rc.load(rc.resolve(x)) for x in args.recipes]
    ids = store.read_set(args.set)
    c = args.cell
    font = _font(14)
    # Columns: the photo crop (from the first recipe), then each recipe's seeds.
    cols = [("photo", None, None)]
    for r in recipes:
        cols += [(f"{r.name} s{s}", r, s) for s in r.seeds]
    pages = [ids[i : i + args.rows] for i in range(0, len(ids), args.rows)]
    out_dir = Path(args.out or "out/compare")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.set}__{'_vs_'.join(r.name for r in recipes)}"
    missing = 0
    for pg, page in enumerate(pages, 1):
        head = 22
        sheet = Image.new("RGB", (len(cols) * c, head + len(page) * c), "white")
        draw = ImageDraw.Draw(sheet)
        for j, (label, _, _) in enumerate(cols):
            draw.text((j * c + 4, 3), label, fill="black", font=font)
        for i, pid in enumerate(page):
            y = head + i * c
            for j, (label, r, seed) in enumerate(cols):
                if r is None:
                    path = store.STAGES / "crop" / recipes[0].crop_key() / f"{pid}.png"
                else:
                    path = store.STAGES / "post" / r.post_key() / f"{pid}_s{seed}.png"
                if path.exists():
                    resample = Image.Resampling.LANCZOS if r is None else Image.Resampling.NEAREST
                    sheet.paste(Image.open(path).convert("RGB").resize((c, c), resample), (j * c, y))
                else:
                    missing += 1
                    draw.text((j * c + 4, y + c // 2), "not run", fill="red", font=font)
            draw.text((4, y + 2), pid[:8], fill="white", font=font, stroke_width=2, stroke_fill="black")
        out = out_dir / (f"{stem}.png" if len(pages) == 1 else f"{stem}_p{pg}.png")
        sheet.save(out)
        print(out)
    if missing:
        print(f"{missing} cells not run yet: ds run <recipe> --set {args.set}")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(prog="ds", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="register new photos and detect faces")
    s.add_argument("--src", default="data/portraits")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("set", help="make or edit a photo set")
    s.add_argument("name")
    s.add_argument("--random", type=int, help="add N random photos (with a face)")
    s.add_argument("--source", help="draw --random from this set instead of all photos")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--add", nargs="+", metavar="ID")
    s.add_argument("--remove", nargs="+", metavar="ID")
    s.set_defaults(fn=cmd_set)

    s = sub.add_parser("sets", help="list sets")
    s.set_defaults(fn=cmd_sets)

    s = sub.add_parser("sheet", help="contact sheet of a set, labeled with ids")
    s.add_argument("name")
    s.add_argument("--cols", type=int, default=10)
    s.add_argument("--cell", type=int, default=160)
    s.add_argument("-o", "--out")
    s.set_defaults(fn=cmd_sheet)

    s = sub.add_parser("run", help="crop -> teacher -> post for a set")
    s.add_argument("recipe", help="recipes/<name>.toml or a path")
    s.add_argument("--set", required=True)
    s.add_argument("--seeds", type=int, nargs="+", help="override the recipe's seeds")
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("compare", help="side-by-side sheet of recipes on a set")
    s.add_argument("recipes", nargs="+")
    s.add_argument("--set", required=True)
    s.add_argument("--rows", type=int, default=25, help="photos per page")
    s.add_argument("--cell", type=int, default=192)
    s.add_argument("-o", "--out")
    s.set_defaults(fn=cmd_compare)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
