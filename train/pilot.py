"""Pilot student: the cutout photo -> the 128 px, 8-color sprite, with a small U-Net.

Trained on the reviewed picks (latest pick per photo, recipes that share v8's crop), split by photo:
one in ten photos is held out as a fixed test sheet. Meant to learn early what the real training
needs (blur with L1 alone? GAN loss? model size?), not to make the final model.

    uv run python train/pilot.py --size 64 --epochs 150 --name l1-64
    uv run python train/pilot.py --size 128 --epochs 150 --gan --name gan-128

Writes out/train/<name>/: log.txt, test_<epoch>.png (photo | target | output | output in 8 colors),
model.pt and model.onnx.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ds import recipe as rc, store  # noqa: E402
from ds.review import excluded, load_decisions  # noqa: E402


# ---------------------------------------------------------------- data

def pairs(crop_recipe: str = "v8") -> list[tuple[str, Path, Path]]:
    """(photo id, input crop, target sprite) for every photo's newest pick."""
    crop_key = rc.load(rc.resolve(crop_recipe)).crop_key()
    by_gen = {}
    for f in sorted(Path("recipes").glob("*.toml")):
        r = rc.load(f)
        if r.crop_key() == crop_key:
            by_gen[r.gen_key()] = r
    decisions = load_decisions()
    gone = excluded(decisions)
    last = {}
    for d in decisions:
        if d.get("gen") in by_gen:
            last[(d["photo"], d["gen"])] = d
    newest = {}
    for d in last.values():
        if d["verdict"] == "pick" and d["photo"] not in gone:
            if d["photo"] not in newest or d["at"] > newest[d["photo"]]["at"]:
                newest[d["photo"]] = d
    out = []
    for pid, d in sorted(newest.items()):
        x = store.STAGES / "crop" / crop_key / f"{pid}.png"
        y = store.STAGES / "post" / d["post"] / f"{pid}_s{d['seed']}.png"
        if x.exists() and y.exists():
            out.append((pid, x, y))
    return out


def is_test(pid: str) -> bool:
    return int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 10 == 0


def load(items, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _, x, y in items:
        xs.append(np.asarray(Image.open(x).convert("RGB").resize((size, size), Image.LANCZOS)))
        # The sprite is a flat 8-color image: shrink it without inventing new colors.
        ys.append(np.asarray(Image.open(y).convert("RGB").resize((size, size), Image.NEAREST)))
    t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255
    return t(xs), t(ys)


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None, None], y.flip(-1), y)
    # Lighting jitter on the photo only: the target stays the same drawing.
    b = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5) * 0.3
    c = 1 + (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5) * 0.3
    tint = 1 + (torch.rand(x.shape[0], 3, 1, 1, device=x.device) - 0.5) * 0.1
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * c + mean + b) * tint
    return x.clamp(0, 1), y


# ---------------------------------------------------------------- models

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, base: int = 32, depth: int = 4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.inp = block(3, ch[0])
        self.down = nn.ModuleList(block(a, b) for a, b in zip(ch, ch[1:]))
        self.mid = block(ch[-1], ch[-1])
        self.up = nn.ModuleList(block(b + a, a) for a, b in zip(reversed(ch[:-1]), reversed(ch[1:])))
        self.out = nn.Conv2d(ch[0], 3, 1)

    def forward(self, x):
        skips = [self.inp(x)]
        h = skips[0]
        for d in self.down:
            h = d(F.avg_pool2d(h, 2))
            skips.append(h)
        h = self.mid(skips.pop())
        for u in self.up:
            h = u(torch.cat([F.interpolate(h, scale_factor=2, mode="nearest"), skips.pop()], 1))
        return torch.sigmoid(self.out(h))


class Patch(nn.Module):
    """pix2pix's conditional PatchGAN: judges (photo, sprite) in overlapping patches."""

    def __init__(self, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, base, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.GroupNorm(8, base * 2), nn.LeakyReLU(0.2),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.GroupNorm(8, base * 4), nn.LeakyReLU(0.2),
            nn.Conv2d(base * 4, 1, 3, 1, 1))

    def forward(self, x, y):
        return self.net(torch.cat([x, y], 1))


# ---------------------------------------------------------------- sheet

def sheet(x, y, p, path: Path, n: int = 24):
    def img(t):
        return Image.fromarray((t.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    s = x.shape[-1]
    cell = max(s, 128)
    rows = []
    for i in range(min(n, x.shape[0])):
        out = img(p[i])
        quant = out.quantize(8, method=Image.Quantize.MEDIANCUT).convert("RGB")
        row = [img(t).resize((cell, cell), Image.NEAREST) for t in (x[i], y[i])]
        row += [out.resize((cell, cell), Image.NEAREST), quant.resize((cell, cell), Image.NEAREST)]
        rows.append(row)
    cols = 2  # two examples side by side, each photo | target | output | 8 colors
    W, H = cols * 4 * cell + (cols - 1) * 12, ((len(rows) + cols - 1) // cols) * cell
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    for k, row in enumerate(rows):
        ox, oy = (k % cols) * (4 * cell + 12), (k // cols) * cell
        for j, im in enumerate(row):
            canvas.paste(im, (ox + j * cell, oy))
    canvas.save(path)


# ---------------------------------------------------------------- train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--gan", action="store_true", help="add pix2pix's PatchGAN loss to L1")
    ap.add_argument("--l1", type=float, default=100.0, help="L1 weight when --gan")
    ap.add_argument("--every", type=int, default=25, help="test sheet every N epochs")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path("out/train") / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.txt").open("a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    items = pairs()
    train = [p for p in items if not is_test(p[0])]
    test = [p for p in items if is_test(p[0])]
    xtr, ytr = (t.to(dev) for t in load(train, a.size))
    xte, yte = (t.to(dev) for t in load(test, a.size))
    (out / "test_ids.json").write_text(json.dumps([p[0] for p in test]))

    torch.manual_seed(0)
    g = UNet(a.base).to(dev)
    og = torch.optim.Adam(g.parameters(), 2e-4, betas=(0.5, 0.999))
    if a.gan:
        d = Patch(a.base).to(dev)
        od = torch.optim.Adam(d.parameters(), 2e-4, betas=(0.5, 0.999))
    params = sum(p.numel() for p in g.parameters())
    say(f"{a.name}: {len(train)} train / {len(test)} test pairs, {a.size} px, {params / 1e6:.2f}M params, "
        f"{'L1 + GAN' if a.gan else 'L1'}, {dev}")

    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        g.train()
        perm = torch.randperm(len(xtr), device=dev)
        tl = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            x, y = augment(xtr[idx], ytr[idx])
            p = g(x)
            l1 = F.l1_loss(p, y)
            if a.gan:
                # discriminator: real pairs -> 1, generated -> 0 (least squares)
                ld = (F.mse_loss(d(x, y), torch.ones_like(d(x, y))) +
                      F.mse_loss(d(x, p.detach()), torch.zeros_like(d(x, y)))) / 2
                od.zero_grad()
                ld.backward()
                od.step()
                fake = d(x, p)
                loss = F.mse_loss(fake, torch.ones_like(fake)) + a.l1 * l1
            else:
                loss = l1
            og.zero_grad()
            loss.backward()
            og.step()
            tl += l1.item() * len(idx)
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            g.eval()
            with torch.no_grad():
                pt = torch.cat([g(xte[i:i + 32]) for i in range(0, len(xte), 32)])
                te = F.l1_loss(pt, yte).item()
            el = time.time() - t0
            say(f"epoch {ep:>4}  train L1 {tl / len(xtr):.4f}  test L1 {te:.4f}  "
                f"{el / 60:.1f} min, about {el / ep * (a.epochs - ep) / 60:.0f} min left")
            if ep == 1 or ep % a.every == 0 or ep == a.epochs:
                sheet(xte, yte, pt, out / f"test_{ep:04d}.png")

    g = g.cpu().eval()
    torch.save(g.state_dict(), out / "model.pt")
    try:
        torch.onnx.export(g, torch.rand(1, 3, a.size, a.size), out / "model.onnx", opset_version=17,
                          input_names=["photo"], output_names=["sprite"], dynamo=False)
        say(f"model.onnx: {(out / 'model.onnx').stat().st_size / 1e6:.1f} MB (fp32)")
    except Exception as e:  # the pilot's point is the sheet; export is a bonus
        say(f"onnx export failed: {e}")
    say(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
