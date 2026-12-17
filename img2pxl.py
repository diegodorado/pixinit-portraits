"""Photo -> pixel-art sprite, for quick tries on a few photos (the dataset factory is `ds`).

See ds/teacher.py for the backends and conditioning modes.
"""

import argparse
import time
from pathlib import Path

import cv2
from PIL import Image

from ds.faces import crop_face, detect_face
from ds.post import quantize
from ds.teacher import BACKENDS, NEG, PROMPT, Teacher, TeacherParams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path, help="input photo(s)")
    ap.add_argument("-b", "--backend", default="sd15",
                    help=f"comma-separated, any of: {','.join(BACKENDS)} (default: sd15)")
    ap.add_argument("-c", "--cond", choices=["canny", "img2img"], default="canny")
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, help="denoising steps (default per backend)")
    ap.add_argument("--guidance", type=float, help="CFG scale (default per backend; <=1 ignores --neg)")
    ap.add_argument("--control", type=float, default=0.55, help="canny: controlnet_conditioning_scale")
    ap.add_argument("--strength", type=float, default=0.6, help="img2img: how far to move from the photo (0-1)")
    ap.add_argument("--face", type=float, default=0.0, help="IP-Adapter face identity scale, e.g. 0.5 (0 = off)")
    ap.add_argument("--lora", type=float, default=1.0, help="pixel-art LoRA scale")
    ap.add_argument("--px", type=int, default=128, help="final sprite resolution")
    ap.add_argument("--colors", type=int, default=8)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--neg", default=NEG)
    args = ap.parse_args()

    names = [b.strip() for b in args.backend.split(",") if b.strip()]
    if bad := [b for b in names if b not in BACKENDS]:
        ap.error(f"unknown backend(s): {bad}")

    args.out.mkdir(parents=True, exist_ok=True)
    sprites: dict[Path, list[Image.Image]] = {}

    for name in names:
        params = TeacherParams(
            backend=name, cond=args.cond, strength=args.strength, control=args.control, face=args.face,
            lora=args.lora, steps=args.steps, guidance=args.guidance, prompt=args.prompt, neg=args.neg,
        )
        tag = f"{name}-{args.cond}" + (f"-face{args.face:g}" if args.face > 0 else "")
        t0 = time.perf_counter()
        teacher = Teacher(params)
        print(f"[{tag}] loaded in {time.perf_counter() - t0:.1f}s on {teacher.device}")

        for path in args.images:
            img = cv2.imread(str(path))
            if img is None:
                print(f"skip (unreadable): {path}")
                continue
            face = detect_face(img)
            if face is None:
                print(f"  no face found in {path.name}, using center crop")
            rgb = crop_face(img, face, teacher.size)
            ref = crop_face(img, face, 224, zoom=1.2)

            t0 = time.perf_counter()
            gen = teacher.generate(rgb, ref, args.seed)
            dt = time.perf_counter() - t0

            stem = args.out / path.stem
            Image.fromarray(rgb).save(f"{stem}_crop.png")
            gen.save(f"{stem}_{tag}_gen.png")
            sprite = quantize(gen, args.px, args.colors)
            sprite.save(f"{stem}_{tag}_{args.px}px.png")
            sprites.setdefault(path, []).append(sprite)
            print(f"[{tag}] {path.name}: {dt:.1f}s ({teacher.size}px, {teacher.steps} steps, cfg {teacher.guidance})")

        teacher.close()

    # Side-by-side strip per photo: crop | one sprite per backend (scaled up, nearest).
    view = 512
    for path, imgs in sprites.items():
        crop = Image.open(args.out / f"{path.stem}_crop.png").resize((view, view))
        strip = Image.new("RGB", (view * (len(imgs) + 1), view), "white")
        strip.paste(crop, (0, 0))
        for i, s in enumerate(imgs, 1):
            strip.paste(s.resize((view, view), Image.Resampling.NEAREST), (view * i, 0))
        suffix = f"_face{args.face:g}" if args.face > 0 else ""
        strip.save(args.out / f"{path.stem}_compare_{args.cond}{suffix}.png")


if __name__ == "__main__":
    main()
