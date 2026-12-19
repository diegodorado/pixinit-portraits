"""Age and gender labels for photos that have none we can use commercially (FFHQ).

FFHQ-Aging's labels are CC BY-NC-SA, so they can't shape a commercial dataset. Instead: CLIP
(openai/clip-vit-large-patch14, MIT) embeds each face, and a small linear classifier learns age
band and gender from FairFace's human labels (CC BY 4.0). 20% of FairFace is held out to report
accuracy. The labels go into the source's meta.jsonl and the registry, as attrs age, gender and
labeled_by.
"""

import json

import cv2
import numpy as np
import torch

from . import store
from .faces import crop_face

MODEL = "openai/clip-vit-large-patch14"
LABELED_BY = "clip-l14 + linear probe on FairFace"
CACHE = store.ROOT / "labels"
AGES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
GENDERS = ["female", "male"]


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def embed(photos: list[store.Photo]) -> np.ndarray:
    """Unit-length CLIP image embeddings of the face crops, cached by photo id."""
    from transformers import CLIPModel, CLIPProcessor

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "clip-l14.npz"
    cache = dict(np.load(path)) if path.exists() else {}
    todo = [p for p in photos if p.id not in cache]
    if todo:
        dev = _device()
        model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(MODEL)
        for i in range(0, len(todo), 64):
            batch = todo[i : i + 64]
            # The same framing for every source: the face and some hair, at 224 px.
            ims = [cv2.cvtColor(crop_face(cv2.imread(p.src), p.face_square, 224, 1.5), cv2.COLOR_BGR2RGB)
                   for p in batch]
            with torch.no_grad():
                x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
                e = model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
                e = (e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            cache.update({p.id: v for p, v in zip(batch, e)})
            if (i // 64) % 20 == 0:
                print(f"  embedded {i + len(batch)}/{len(todo)}")
        np.savez(path, **cache)
    return np.stack([cache[p.id] for p in photos])


def _train(x: np.ndarray, y: np.ndarray, n_classes: int, epochs: int = 300) -> torch.nn.Linear:
    torch.manual_seed(0)
    lin = torch.nn.Linear(x.shape[1], n_classes)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    X, Y = torch.tensor(x), torch.tensor(y)
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(X), Y).backward()
        opt.step()
    return lin


def _predict(lin: torch.nn.Linear, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return lin(torch.tensor(x)).argmax(-1).numpy()


def run(sources: list[str]) -> None:
    photos = store.load_photos()
    ff = [p for p in photos.values() if p.source == "fairface" and p.face
          and p.attrs.get("age") in AGES and p.attrs.get("gender", "").lower() in GENDERS]
    xf = embed(ff)
    ya = np.array([AGES.index(p.attrs["age"]) for p in ff])
    yg = np.array([GENDERS.index(p.attrs["gender"].lower()) for p in ff])

    # Held-out accuracy first, then train on all of FairFace.
    rng = np.random.default_rng(0)
    test = rng.random(len(ff)) < 0.2
    for name, y, n in [("age band", ya, len(AGES)), ("gender", yg, len(GENDERS))]:
        pred = _predict(_train(xf[~test], y[~test], n), xf[test])
        exact = (pred == y[test]).mean()
        line = f"{name}: {exact:.0%} exact on {test.sum()} held-out FairFace photos"
        if name == "age band":
            line += f", {(abs(pred - y[test]) <= 1).mean():.0%} within one band"
        print(line)
    lin_a, lin_g = _train(xf, ya, len(AGES)), _train(xf, yg, len(GENDERS))

    for source in sources:
        ps = [p for p in photos.values() if p.source == source and p.face]
        x = embed(ps)
        ages, genders = _predict(lin_a, x), _predict(lin_g, x)
        new = {}
        for p, a, g in zip(ps, ages, genders):
            keep = {k: v for k, v in p.attrs.items() if k not in ("age", "gender", "glasses", "labeled_by")}
            p.attrs = {**keep, "age": AGES[a], "gender": GENDERS[g], "labeled_by": LABELED_BY}
            new[p.src.rsplit("/", 1)[-1]] = p.attrs
        # Same labels in the source's meta.jsonl, so a later ingest doesn't undo them.
        meta = store.SOURCES / source / "meta.jsonl"
        rows = [json.loads(l) for l in meta.read_text().splitlines() if l.strip()]
        for r in rows:
            if r["file"] in new:
                r["attrs"] = new[r["file"]]
            else:  # no face: drop the non-commercial labels anyway
                r["attrs"] = {k: v for k, v in r["attrs"].items() if k not in ("age", "gender", "glasses")}
        meta.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{source}: labeled {len(ps)} photos")
    store.save_photos(photos)


# ---------------------------------------------------------------- facial hair
# Zero-shot CLIP on the men's face crops. Its 4-way guess is unreliable (most clean-shaven men come
# out "stubble"), but a confident beard or mustache is right; everything else is drawn clean-shaven,
# which also stops a shadow of stubble turning into a full mustache (round6, 2026-12-18).
FACIAL_HAIR = {
    "none": "a close-up photo of a clean-shaven man with a smooth bare chin and no mustache",
    "stubble": "a close-up photo of a man with light stubble, a faint five o'clock shadow",
    "mustache": "a close-up photo of a man with a mustache and a shaved chin",
    "beard": "a close-up photo of a man with a full beard",
}
FACIAL_HAIR_MIN = 0.75
FACIAL_HAIR_BY = "clip-l14 zero-shot v1"


def facial_hair(sources: list[str]) -> None:
    """attrs facial_hair = beard | mustache | none, for the men of these sources."""
    from transformers import CLIPModel, CLIPProcessor

    photos = store.load_photos()
    men = [p for p in photos.values() if p.source in sources and p.face and p.attrs.get("gender") == "male"]
    dev = _device()
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
    with torch.no_grad():
        t = proc.tokenizer(list(FACIAL_HAIR.values()), padding=True, return_tensors="pt").to(dev)
        te = torch.nn.functional.normalize(model.text_projection(model.text_model(**t).pooler_output), dim=-1)
        keys = list(FACIAL_HAIR)
        for i in range(0, len(men), 64):
            batch = men[i : i + 64]
            ims = [crop_face(cv2.imread(p.src), p.face_square, 224, 1.5) for p in batch]  # RGB
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            ie = torch.nn.functional.normalize(model.visual_projection(model.vision_model(pixel_values=x).pooler_output), dim=-1)
            probs = (100 * ie @ te.T).softmax(-1).float().cpu().numpy()
            for p, pr in zip(batch, probs):
                k = keys[pr.argmax()]
                p.attrs["facial_hair"] = k if k in ("beard", "mustache") and pr.max() >= FACIAL_HAIR_MIN else "none"
                p.attrs["facial_hair_by"] = FACIAL_HAIR_BY
    # Also in each source's meta.jsonl, so a later ingest keeps them.
    by_file = {(p.source, p.src.rsplit("/", 1)[-1]): p.attrs for p in men}
    for source in sources:
        meta = store.SOURCES / source / "meta.jsonl"
        rows = [json.loads(l) for l in meta.read_text().splitlines() if l.strip()]
        for r in rows:
            if (source, r["file"]) in by_file:
                r["attrs"] = by_file[(source, r["file"])]
        meta.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    store.save_photos(photos)
    from collections import Counter

    print(f"facial hair for {len(men)} men:", dict(Counter(p.attrs["facial_hair"] for p in men)))
