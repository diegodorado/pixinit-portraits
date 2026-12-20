"""ds: the dataset factory's command line.

  ds ingest [--src DIR]                   register new photos (data/sources/* by default), detect faces
  ds fetch [--all]                        fresh clone: download the manifest's photos, ingest them
  ds label [--source ffhq]                age and gender labels from CLIP, trained on FairFace
  ds manifest                             rewrite manifest.jsonl and CREDITS.md (ingest does it too)
  ds quality                              measure photos as portrait inputs (ingest does it for new ones)
  ds set NAME --random N | --add ID...    make or edit a photo set (e.g. golden); --portrait filters
  ds sets                                 list sets
  ds sheet NAME                           contact sheet of a set, labeled with ids
  ds run RECIPE --set NAME                crop -> teacher -> post, skipping what's cached (--crop-only)
  ds remove ID... --note TEXT [--by WHO]  remove photos from the dataset (e.g. Claude's screen)
  ds drop RECIPE ID SEED... --note TEXT   hide single drawings from review (Claude's drawing screen)
  ds review RECIPE --set NAME             web page: pick the best result, none is good, or remove the photo
  ds stats [RECIPE...]                    review results: acceptance per recipe and set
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
from .faces import best_face, crop_face, detect_faces, yaw
from . import manifest
from .prompt import neg_extra, who
from .quality import PORTRAIT, SKIP_AGES, is_portrait, measure, needs_measure
from .post import quantize

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# ---------------------------------------------------------------- ingest

def _ingest_files(args) -> list[tuple[Path, str, dict]]:
    """(file, source, labels) to consider: data/sources/<source>/ with meta.jsonl, or --src."""
    if args.src and not (Path(args.src) / "meta.jsonl").exists():
        src = Path(args.src)
        return [(f, src.name, {}) for f in sorted(src.rglob("*")) if f.suffix.lower() in IMAGE_EXTS]
    dirs = [Path(args.src)] if args.src else sorted(p for p in store.SOURCES.glob("*") if p.is_dir())
    out = []
    for d in dirs:
        meta_path = d / "meta.jsonl"
        meta = {}
        if meta_path.exists():
            for line in meta_path.read_text().splitlines():
                if line.strip():
                    m = json.loads(line)
                    meta[m["file"]] = m.get("attrs", {})
        out += [(f, d.name, meta.get(f.name, {})) for f in sorted(d.iterdir()) if f.suffix.lower() in IMAGE_EXTS]
    return out


def cmd_ingest(args) -> None:
    photos = store.load_photos()
    known_src = {p.src: p for p in photos.values()}
    pinned = manifest.pinned_ids()  # ids the sets and decisions use, whatever the file's bytes
    new, no_face, relabeled = [], 0, 0
    for f, source, attrs in _ingest_files(args):
        if str(f) in known_src:
            p = known_src[str(f)]
            if p.attrs != attrs:  # the source's labels changed: keep the registry in step
                p.attrs, relabeled = attrs, relabeled + 1
            continue
        data = f.read_bytes()
        pid = pinned.get(str(f)) or hashlib.sha1(data).hexdigest()[:12]
        if pid in photos:
            continue
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip (unreadable): {f}")
            continue
        row = best_face(detect_faces(img))
        no_face += row is None
        p = store.Photo(id=pid, src=str(f), w=img.shape[1], h=img.shape[0],
                        face=None if row is None else [round(float(v), 2) for v in row],
                        source=source, attrs=attrs, quality=measure(img))
        photos[pid] = p
        new.append(p)
        if len(new) % 1000 == 0:
            store.append_photos(new[-1000:])
            print(f"  {len(new)}...")
    if relabeled:
        store.save_photos(photos)  # rewrites the whole registry, new photos included
        print(f"updated labels of {relabeled} photos")
    else:
        store.append_photos(new[len(new) // 1000 * 1000 :])
    print(f"ingested {len(new)} new photos ({no_face} without a face); {len(photos)} total")
    if new or relabeled:
        print(f"manifest.jsonl and CREDITS.md: {manifest.write(photos)} photos")


def cmd_manifest(args) -> None:
    print(f"manifest.jsonl and CREDITS.md: {manifest.write(store.load_photos())} photos")


def cmd_fetch(args) -> None:
    """Rebuild data/ on a fresh clone: download the manifest's photos, then ingest them."""
    from .sources import fetch_files

    rows = [r for r in manifest.load() if args.all or r["use"] == "commercial"]
    if args.source:
        rows = [r for r in rows if r["source"] in args.source]
    by_source: dict[str, list[dict]] = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    for source, rs in sorted(by_source.items()):
        print(f"{source}: {len(rs)} photos")
        fetch_files(source, [r["file"] for r in rs], {r["file"]: r["attrs"] for r in rs})
    cmd_ingest(argparse.Namespace(src=None))
    have = store.load_photos()
    missing = [r["id"] for r in rows if r["id"] not in have]
    print(f"{len(rows) - len(missing)} of {len(rows)} manifest photos registered"
          + (f"; missing: {missing[:5]}..." if missing else ""))


def cmd_quality(args) -> None:
    """Measure photos registered before quality.py existed (or all, with --redo)."""
    photos = store.load_photos()
    todo = [p for p in photos.values() if args.redo or needs_measure(p.quality)]
    for n, p in enumerate(todo, 1):
        img = cv2.imread(p.src)
        p.quality = measure(img) if img is not None else {"faces": 0}
        if n % 1000 == 0:
            print(f"  {n}/{len(todo)}")
    store.save_photos(photos)
    by_source: dict[str, list[int]] = {}
    for p in photos.values():
        c = by_source.setdefault(p.source, [0, 0])
        c[0] += 1
        c[1] += is_portrait(p.quality)
    print(f"measured {len(todo)}. Portraits by {PORTRAIT}:")
    for src, (n, ok) in sorted(by_source.items()):
        print(f"  {src:<10} {ok:>6} of {n:>6} ({100 * ok / n:.0f}%)")


# ---------------------------------------------------------------- sets

AGE3 = {"0-2": "child", "3-9": "child", "10-19": "child", "20-29": "adult", "30-39": "adult",
        "40-49": "adult", "50-59": "older", "60-69": "older", "70+": "older"}


def photo_fields(p: store.Photo) -> dict:
    """What --where and --stratify can use: source, the photo's labels, age3 (from age), and
    use (commercial or noncommercial, from the license)."""
    f = {"source": p.source, **p.attrs}
    f["use"] = manifest.use(p)
    if "age" in p.attrs:
        f["age3"] = AGE3.get(p.attrs["age"], "")
    return f


def cmd_set(args) -> None:
    photos = store.load_photos()
    path = store.SETS / f"{args.name}.txt"
    ids = store.read_set(args.name) if path.exists() else []
    if args.random or args.stratify:
        pool = store.read_set(args.from_set) if args.from_set else list(photos)
        from .review import excluded

        seen = {i for s in args.not_in for i in store.read_set(s)} | excluded()
        pool = [i for i in pool if i not in seen]
        conds = [w.split("=", 1) for w in args.where or []]
        pool = [
            i for i in pool
            if i not in ids and photos[i].face and photos[i].face_square[2] >= args.min_face
            and yaw(photos[i].face) <= args.max_yaw
            and (not args.portrait or (is_portrait(photos[i].quality)
                                       and photos[i].attrs.get("age") not in SKIP_AGES))
            and all(photo_fields(photos[i]).get(k) == v for k, v in conds)
        ]
        rng = random.Random(args.seed)
        if args.stratify:
            keys = args.stratify.split(",")
            cells: dict[tuple, list[str]] = {}
            for i in pool:
                f = photo_fields(photos[i])
                cells.setdefault(tuple(f.get(k, "") for k in keys), []).append(i)
            for cell in sorted(cells):
                ids += rng.sample(cells[cell], min(args.per, len(cells[cell])))
            print(f"{len(cells)} cells of {keys}, up to {args.per} each")
        else:
            ids += rng.sample(pool, min(args.random, len(pool)))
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
    from .review import excluded

    gone = excluded()
    if skipped := [i for i in ids if i in gone]:
        ids = [i for i in ids if i not in gone]
        print(f"skipping {len(skipped)} photos removed in review")
    if args.limit:
        ids = ids[: args.limit]

    crop_d = store.stage_dir("crop", r.crop_key(), {"crop": asdict(r.crop), "size": r.crop_size})
    gen_d = store.stage_dir("gen", r.gen_key(), {"crop": r.crop_key(), "teacher": asdict(r.teacher)})
    post_d = store.stage_dir("post", r.post_key(), {"gen": r.gen_key(), "post": asdict(r.post)})
    print(f"recipe {r.name}: crop {r.crop_key()}  gen {r.gen_key()}  post {r.post_key()}")

    # crop (and with a bg, the person's mask): all first, so the matte model is gone before the teacher
    matte = None
    bg = None
    if r.crop.bg:
        from .matte import flatten, hex_rgb

        bg = hex_rgb(r.crop.bg)
    for pid in ids:
        p = photos[pid]
        crop_png, ref_png = crop_d / f"{pid}.png", crop_d / f"{pid}_ref.png"
        if crop_png.exists():
            continue
        img = cv2.imread(p.src)
        crop = crop_face(img, p.face_square, r.crop_size, r.crop.zoom)
        if bg:
            if matte is None:
                from .matte import Matte

                matte = Matte()
                print(f"background removal loaded on {matte.device}")
            mask = matte.mask(crop)
            Image.fromarray(crop).save(crop_d / f"{pid}_photo.png")
            Image.fromarray(mask).save(crop_d / f"{pid}_mask.png")
            crop = flatten(crop, mask, bg)
        Image.fromarray(crop_face(img, p.face_square, r.crop.ref_size, r.crop.ref_zoom)).save(ref_png)
        Image.fromarray(crop).save(crop_png)  # last: its existence marks the crop as done
    if args.crop_only:
        print(f"cropped {len(ids)} photos in {crop_d}")
        return
    if matte is not None:
        del matte
        import gc

        gc.collect()

    teacher = None
    made = cached = 0
    t_gen = 0.0
    for n, pid in enumerate(ids, 1):
        p = photos[pid]
        crop_png, ref_png = crop_d / f"{pid}.png", crop_d / f"{pid}_ref.png"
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
                out = teacher.generate(crop, ref, seed, who(p.attrs, r.teacher.labels), neg_extra(p.attrs, r.teacher.labels))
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
                mask = Image.open(crop_d / f"{pid}_mask.png") if bg and r.post.bg_lock else None
                quantize(Image.open(gen_png), r.post.px, r.post.colors, mask, bg).save(post_png)
    if teacher is not None:
        teacher.close()
    avg = f", {t_gen / made:.1f}s each" if made else ""
    print(f"done: {made} generated{avg}, {cached} cached")


# ---------------------------------------------------------------- review

def cmd_remove(args) -> None:
    from .review import DECISIONS, _lock

    photos = store.load_photos()
    if bad := [i for i in args.ids if i not in photos]:
        sys.exit(f"unknown photo ids: {' '.join(bad)}")
    at = time.strftime("%Y-%m-%dT%H:%M:%S")
    with _lock, DECISIONS.open("a") as f:
        for i in args.ids:
            f.write(json.dumps({"photo": i, "verdict": "exclude", "note": args.note, "by": args.by, "at": at}) + "\n")
    print(f"removed {len(args.ids)} photos ({args.by}: {args.note})")


def cmd_drop(args) -> None:
    """Hide single drawings from review; when every drawing of the photo is gone, it counts as none good."""
    from .review import DECISIONS, DROPS, _lock, dropped

    r = rc.load(rc.resolve(args.recipe))
    if args.id not in store.load_photos():
        sys.exit(f"unknown photo id {args.id!r}")
    if bad := [s for s in args.seeds if s not in r.seeds]:
        sys.exit(f"not seeds of {r.name}: {bad}")
    at = time.strftime("%Y-%m-%dT%H:%M:%S")
    with _lock:
        with DROPS.open("a") as f:
            for seed in args.seeds:
                f.write(json.dumps({"photo": args.id, "seed": seed, "recipe": r.name, "gen": r.gen_key(),
                                    "note": args.note, "by": args.by, "at": at}) + "\n")
        if dropped(r.gen_key()).get(args.id, set()) >= set(r.seeds):
            with DECISIONS.open("a") as f:
                f.write(json.dumps({"photo": args.id, "verdict": "reject", "seed": None, "recipe": r.name,
                                    "gen": r.gen_key(), "post": r.post_key(), "note": args.note,
                                    "by": args.by, "at": at}) + "\n")
            print(f"{args.id}: every drawing dropped, counted as none good")
    print(f"dropped {args.id} seeds {args.seeds} ({args.by}: {args.note})")


def cmd_review(args) -> None:
    from .review import serve

    serve(rc.load(rc.resolve(args.recipe)), args.set, args.port, not args.no_open)


# ---------------------------------------------------------------- stats

def cmd_stats(args) -> None:
    """Per recipe and set: how many photos were picked, rejected, removed or not yet decided."""
    from .review import latest, load_decisions

    decisions = load_decisions()
    recipes = [rc.load(rc.resolve(x)) for x in args.recipes] if args.recipes else [
        rc.load(p) for p in sorted(Path("recipes").glob("*.toml"))]
    sets = args.sets or store.list_sets()
    print(f"{'recipe':<12}{'set':<16}{'photos':>7}{'picked':>8}{'none':>6}{'removed':>9}{'open':>6}{'accept':>8}")
    for r in recipes:
        by, gone = latest(decisions, r.gen_key())
        for name in sets:
            ids = store.read_set(name)
            reviewed = [i for i in ids if i in by and i not in gone]
            if not reviewed and not args.all:
                continue
            picked = sum(by[i]["verdict"] == "pick" for i in reviewed)
            none = sum(by[i]["verdict"] == "reject" for i in reviewed)
            removed = sum(i in gone for i in ids)
            open_ = len(ids) - removed - len(reviewed)
            rate = f"{100 * picked / (picked + none):.0f}%" if picked + none else "-"
            print(f"{r.name:<12}{name:<16}{len(ids):>7}{picked:>8}{none:>6}{removed:>9}{open_:>6}{rate:>8}")
    print("accept = picked / (picked + none); removed photos don't count")


# ---------------------------------------------------------------- compare

def cmd_preview(args) -> None:
    """A local page of every picked pair so far: the dataset as it stands (out/preview.html)."""
    import html
    import os

    from .review import excluded, load_decisions

    photos = store.load_photos()
    by_gen = {}
    for f in sorted(Path("recipes").glob("*.toml")):
        r = rc.load(f)
        by_gen[r.gen_key()] = r
    decisions = load_decisions()
    gone = excluded(decisions)
    # The latest decision per photo and teacher; a photo picked under several recipes shows once,
    # with its newest pick.
    last: dict[tuple[str, str], dict] = {}
    for d in decisions:
        last[(d["photo"], d.get("gen"))] = d
    newest: dict[str, dict] = {}
    for d in last.values():
        if d["verdict"] == "pick" and d["photo"] in photos and d["photo"] not in gone and d.get("gen") in by_gen:
            if d["photo"] not in newest or d["at"] > newest[d["photo"]]["at"]:
                newest[d["photo"]] = d
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rel = lambda p: html.escape(os.path.relpath(p, out.parent))
    cards = []
    # Newest recipe first (its picks were judged with the latest bar), then in review order.
    order = sorted(newest.values(), key=lambda d: d["at"])
    order.sort(key=lambda d: by_gen[d["gen"]].name, reverse=True)
    for d in order:
        p, r = photos[d["photo"]], by_gen[d["gen"]]
        crop_d = store.STAGES / "crop" / r.crop_key()
        photo = crop_d / f"{p.id}.png"  # the student's input: what the teacher saw (no background in v6+)
        drawing = store.STAGES / "gen" / d["gen"] / f"{p.id}_s{d['seed']}.png"
        sprite = store.STAGES / "post" / d["post"] / f"{p.id}_s{d['seed']}.png"
        if not (photo.exists() and drawing.exists()):
            continue
        ok = is_portrait(p.quality) and p.attrs.get("age") not in SKIP_AGES
        tags = [r.name, p.source, p.attrs.get("age", "?"), p.attrs.get("gender", "?")]
        if not ok:
            tags.append("fails today's filter")
        cards.append(
            f'<figure data-recipe="{html.escape(r.name)}" data-ok="{int(ok)}" data-src="{p.source}" '
            f'title="{" · ".join(html.escape(str(x)) for x in tags)} · {p.id}">'
            f'<img src="{rel(photo)}" loading="lazy"><img src="{rel(drawing)}" loading="lazy">'
            f'<img class="px" src="{rel(sprite)}" loading="lazy"></figure>')
    recipes = sorted({c.split('data-recipe="')[1].split('"')[0] for c in cards}, reverse=True)
    current = {r for r in recipes if r >= "v6"}
    buttons = "".join(f'<label><input type="checkbox" value="{x}"{" checked" if x in current else ""}> {x}</label>'
                      for x in recipes)
    out.write_text(PREVIEW_PAGE.replace("{N}", str(len(cards))).replace("{BUTTONS}", buttons)
                   .replace("{STATS}", _progress_html(decisions, by_gen, photos, gone))
                   .replace("{CARDS}", "\n".join(cards)))
    print(f"{out}: {len(cards)} pairs")


# Measured on the M1 (8.8 s a drawing with v8); the 3080 figure is an estimate until measured there.
SEC_PER_DRAWING = {"M1": 8.8, "3080 (est.)": 1.0}
GOAL = 3000


def _progress_html(decisions, by_gen, photos, gone) -> str:
    """Where the dataset stands: acceptance per recipe, review speed, and what 3,000 pairs would take."""
    import datetime as dt
    import html

    sets = {n: set(store.read_set(n)) for n in store.list_sets()}
    batch_of = {}
    for n, ids in sets.items():
        if not n.startswith(("golden", "sweep")):
            for i in ids:
                batch_of.setdefault(i, n)
    last, human_at = {}, {}
    for d in decisions:
        if d.get("gen"):
            last[(d["photo"], d["gen"])] = d
            human_at.setdefault((by_gen[d["gen"]].name if d["gen"] in by_gen else "?", batch_of.get(d["photo"], "?")), []).append(d["at"])
    rows, tot = [], {}
    for key, r in sorted(by_gen.items(), key=lambda kv: kv[1].name):
        ds = [d for (pid, g), d in last.items() if g == key]
        pick = sum(d["verdict"] == "pick" for d in ds if d["photo"] not in gone)
        why = {}
        for d in ds:
            if d["verdict"] == "reject" and d["photo"] not in gone:
                why[d.get("reason") or "other"] = why.get(d.get("reason") or "other", 0) + 1
        none = sum(why.values())
        if pick + none == 0:
            continue
        tot[r.name] = pick
        rate = pick / (pick + none)
        reasons = ", ".join(f"{v} {k}" for k, v in sorted(why.items(), key=lambda kv: -kv[1]))
        rows.append(f'<tr><td>{r.name}</td><td>{pick}</td><td>{none}</td><td class="bar"><i style="width:{rate*100:.0f}%"></i>'
                    f'<b>{rate*100:.0f}%</b></td><td class="dim">{html.escape(reasons)}</td></tr>')
    by_claude = sum(1 for d in decisions if d.get("by") == "claude")
    # Review speed: active time (gaps over 2 minutes are breaks) per batch of 80, latest batches.
    speed = []
    for (rname, batch), ats in human_at.items():
        if not batch.startswith("batch"):
            continue
        ts = sorted(dt.datetime.fromisoformat(a) for a in ats)
        active = sum(g for g in ((b - a).total_seconds() for a, b in zip(ts, ts[1:])) if g < 120)
        speed.append((batch, rname, len(ts), active / 60))
    speed.sort()
    recent = [x for x in speed if x[1] == "v8"][-3:] or speed[-3:]
    min_per_photo = sum(x[3] for x in recent) / max(1, sum(x[2] for x in recent))
    # Projection from the recent v8 batches.
    v8 = [d for (pid, g), d in last.items() if by_gen.get(g) and by_gen[g].name == "v8" and pid not in gone]
    acc = sum(d["verdict"] == "pick" for d in v8) / max(1, len(v8))
    current = sum(v for k, v in tot.items() if k >= "v7")
    left = max(0, GOAL - current)
    photos_to_draw = left / max(acc, 0.01)
    candidates = photos_to_draw / 0.77  # Claude's screen removes about 23% of candidates
    drawings = photos_to_draw * 4
    gen = " · ".join(f"{k}: {drawings * v / 3600:.0f} h" for k, v in SEC_PER_DRAWING.items())
    used = set().union(*sets.values())
    pool = sum(1 for i, p in photos.items() if p.source == "ffhq" and photo_fields(p).get("use") == "commercial"
               and is_portrait(p.quality) and p.attrs.get("age") not in SKIP_AGES and i not in gone and i not in used)
    speed_rows = "".join(f"<tr><td>{b}</td><td>{r}</td><td>{n}</td><td>{m:.0f} min</td></tr>" for b, r, n, m in speed)
    return f"""
<section class="stats">
 <div class="card big"><h2>Progress to {GOAL:,} pairs</h2>
  <div class="goal"><i style="width:{current / GOAL * 100:.1f}%"></i></div>
  <p><b>{current}</b> reviewed pairs from v7 and v8 ({current / GOAL * 100:.0f}%), {sum(tot.values())} picked over all recipes.
  {by_claude} photos removed by Claude's screen before drawing.</p></div>
 <div class="card"><h2>Acceptance per recipe</h2><p class="dim">picked / (picked + none good); removed photos don't count</p>
  <table><tr><th>recipe</th><th>picked</th><th>none</th><th>accepted</th><th>why none</th></tr>{"".join(rows)}</table></div>
 <div class="card"><h2>Review speed</h2><p class="dim">active time; pauses over 2 minutes left out</p>
  <table><tr><th>batch</th><th>recipe</th><th>decisions</th><th>active</th></tr>{speed_rows}</table></div>
 <div class="card"><h2>What the other {left:,} pairs take</h2>
  <p class="dim">from the v8 batches: {acc * 100:.0f}% of drawn photos accepted, 4 drawings each,
  about 23% of candidates removed by the screen, {min_per_photo * 60:.0f} s of review per photo</p>
  <table>
   <tr><td>candidates needed</td><td>{candidates:,.0f} portraits ({pool:,} unused on disk; more FFHQ downloads needed)</td></tr>
   <tr><td>photos to draw</td><td>{photos_to_draw:,.0f} ({drawings:,.0f} drawings)</td></tr>
   <tr><td>drawing time</td><td>{gen}</td></tr>
   <tr><td>Claude's screen</td><td>about {candidates / 110:.0f} batches of 110, roughly 15–20k tokens each</td></tr>
   <tr><td>your review</td><td>{photos_to_draw * min_per_photo / 60:.1f} h at the current pace</td></tr>
   <tr><td>rating 1–4 later</td><td>about {GOAL * 3 / 3600:.1f} h at 3 s a pair</td></tr>
  </table></div>
</section>"""


PREVIEW_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Dataset preview</title>
<style>
  body { margin: 0; font: 14px/1.4 system-ui, sans-serif; background: #f6f5f2; color: #1d1c1a; }
  header { position: sticky; top: 0; background: #fff; border-bottom: 1px solid #e2dfd8; padding: 10px 20px;
           display: flex; gap: 18px; align-items: center; flex-wrap: wrap; z-index: 1; }
  h1 { font-size: 15px; margin: 0; } label { color: #6b6862; cursor: pointer; }
  main { display: grid; grid-template-columns: repeat(auto-fill, minmax(var(--w, 200px), 1fr)); gap: 6px; padding: 12px 20px 40px; }
  figure { margin: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 2px; background: #fff; border-radius: 6px; padding: 2px; }
  img { width: 100%; aspect-ratio: 1; display: block; border-radius: 4px; background: #eeece6; }
  img.px { image-rendering: pixelated; display: none; }
  body.sprites img.px { display: block; } body.sprites figure { grid-template-columns: 1fr 1fr 1fr; }
  body.sprites main { --w: 290px; }
  figure[data-ok="0"] { outline: 2px solid #e8a090; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 12px; padding: 16px 20px 4px; }
  .card { background: #fff; border: 1px solid #e2dfd8; border-radius: 10px; padding: 12px 16px; }
  .card.big { grid-column: 1 / -1; }
  h2 { font-size: 14px; margin: 0 0 6px; } p { margin: 4px 0; } .dim { color: #6b6862; font-size: 12px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
  td, th { text-align: left; padding: 3px 8px 3px 0; border-bottom: 1px solid #f0eee9; vertical-align: top; }
  th { font-weight: 600; color: #6b6862; font-size: 12px; }
  td.bar { position: relative; width: 120px; } td.bar i { position: absolute; left: 0; top: 5px; bottom: 5px; background: #cfe3d3; border-radius: 3px; }
  td.bar b { position: relative; font-weight: 600; padding-left: 4px; }
  .goal { height: 14px; background: #eeece6; border-radius: 7px; overflow: hidden; margin: 6px 0; }
  .goal i { display: block; height: 100%; background: #3d8b5a; }
  #count { color: #6b6862; }
</style></head><body>
<header><h1>Dataset preview: picked pairs</h1><span id="count">{N} pairs</span>
  <span class="dim">photo · drawing (hover for details)</span>
  <span>{BUTTONS}</span>
  <label><input type="checkbox" id="sprites"> show the 128 px sprite</label>
  <label><input type="checkbox" id="okOnly"> only photos that pass today's filter</label>
</header>
{STATS}
<main>{CARDS}</main>
<script>
const boxes = [...document.querySelectorAll("header input[value]")], ok = document.getElementById("okOnly");
function apply() {
  const on = new Set(boxes.filter(b => b.checked).map(b => b.value)); let n = 0;
  for (const f of document.querySelectorAll("figure")) {
    const show = on.has(f.dataset.recipe) && (!ok.checked || f.dataset.ok === "1");
    f.style.display = show ? "" : "none"; n += show;
  }
  document.getElementById("count").textContent = n + " pairs";
}
[...boxes, ok].forEach(b => b.onchange = apply);
document.getElementById("sprites").onchange = e => document.body.classList.toggle("sprites", e.target.checked);
apply();
</script></body></html>
"""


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
    s.add_argument("--src", help="a folder of images (default: every data/sources/<source>/)")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("fetch", help="download the manifest's photos (on a fresh clone) and ingest them")
    s.add_argument("--all", action="store_true", help="non-commercial photos too (review only, never training)")
    s.add_argument("--source", nargs="+", help="only these sources, e.g. ffhq")
    s.set_defaults(fn=cmd_fetch)

    s = sub.add_parser("label", help="age and gender for sources without usable labels (CLIP, see ds/labels.py)")
    s.add_argument("--source", nargs="+", default=["ffhq"])
    s.add_argument("--facial-hair", action="store_true", help="instead: beard / mustache / none for the men")
    s.set_defaults(fn=lambda a: (lambda L: L.facial_hair(a.source) if a.facial_hair else L.run(a.source))(
        __import__("ds.labels", fromlist=["run"])))

    s = sub.add_parser("manifest", help="rewrite manifest.jsonl and CREDITS.md from the registry")
    s.set_defaults(fn=cmd_manifest)

    s = sub.add_parser("quality", help="measure photos as portrait inputs (faces, sharpness, ...)")
    s.add_argument("--redo", action="store_true", help="re-measure every photo")
    s.set_defaults(fn=cmd_quality)

    s = sub.add_parser("set", help="make or edit a photo set")
    s.add_argument("name")
    s.add_argument("--random", type=int, help="add N random photos (with a face)")
    s.add_argument("--stratify", metavar="KEYS", help="add --per photos for each combination, e.g. race,gender,age3")
    s.add_argument("--per", type=int, default=1)
    s.add_argument("--where", nargs="+", action="extend", metavar="K=V",
                   help="only photos matching all of these, e.g. source=ffhq use=commercial")
    s.add_argument("--not-in", nargs="+", action="extend", default=[], metavar="SET",
                   help="leave out photos in these sets")
    s.add_argument("--min-face", type=float, default=0, help="only faces at least this many pixels wide")
    s.add_argument("--max-yaw", type=float, default=float("inf"),
                   help="only heads turned at most this much (0 = facing the camera, ~0.6 = profile)")
    s.add_argument("--from-set", help="draw from this set instead of all photos")
    s.add_argument("--portrait", action="store_true",
                   help="only good portrait inputs: one person, nothing on the face, no kids (see ds/quality.py)")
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
    s.add_argument("--crop-only", action="store_true", help="only crop and cut out (to screen photos first)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("drop", help="hide single drawings from review (Claude's drawing screen)")
    s.add_argument("recipe")
    s.add_argument("id")
    s.add_argument("seeds", type=int, nargs="+")
    s.add_argument("--note", required=True)
    s.add_argument("--by", default="claude")
    s.set_defaults(fn=cmd_drop)

    s = sub.add_parser("remove", help="remove photos from the dataset, with a note (later runs and sets skip them)")
    s.add_argument("ids", nargs="+")
    s.add_argument("--note", required=True)
    s.add_argument("--by", default="human")
    s.set_defaults(fn=cmd_remove)

    s = sub.add_parser("review", help="local web page to pick the best result, reject all, or remove the photo")
    s.add_argument("recipe")
    s.add_argument("--set", required=True)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-open", action="store_true", help="don't open the browser")
    s.set_defaults(fn=cmd_review)

    s = sub.add_parser("stats", help="review results: acceptance per recipe and set")
    s.add_argument("recipes", nargs="*", help="default: every recipe in recipes/")
    s.add_argument("--sets", nargs="+", help="default: every set")
    s.add_argument("--all", action="store_true", help="also list recipe/set pairs with no reviews")
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("preview", help="local page of every picked pair so far (out/preview.html)")
    s.add_argument("-o", "--out", default="out/preview.html")
    s.set_defaults(fn=cmd_preview)

    s = sub.add_parser("compare", help="side-by-side sheet of recipes on a set")
    s.add_argument("recipes", nargs="+")
    s.add_argument("--set", required=True)
    s.add_argument("--rows", type=int, default=25, help="photos per page")
    s.add_argument("--cell", type=int, default=192)
    s.add_argument("-o", "--out")
    s.set_defaults(fn=cmd_compare)

    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up in logs as it happens
    args.fn(args)


if __name__ == "__main__":
    main()
