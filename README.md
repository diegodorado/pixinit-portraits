# img2pxl

A dataset factory: face photos in, pairs of photo and pixel-art portrait out, to train a small
image-to-image model that runs in the browser for [pixinit](../pixinit) (knitting patterns).
The plan and the reasoning are in `../pixinit/docs/portrait-to-pixel-art.md`.

A large "teacher" model (Stable Diffusion with a pixel-art LoRA) draws each portrait; the factory
makes that repeatable and cheap to retune: cached stages, versioned recipes, a fixed golden set to
compare recipes on.

## Setup

```sh
uv sync                                    # Python 3.12; torch picks MPS on a Mac, CUDA on Linux
uv run fetch_portraits.py --shards 0 6 12  # ~1,200 test photos into data/portraits (CC BY-NC 4.0)
uv run ds ingest                           # register them, detect faces
```

Models download from Hugging Face on first use, into `~/.cache/huggingface` (sd15: ~5 GB with
the face adapter; SDXL: ~10 GB more).

## Workflow

```sh
uv run ds sheet golden                     # see the golden set (out/sheets/golden.png)
uv run ds run v1 --set golden              # crop -> teacher -> post, only what's not cached
uv run ds compare v1 v2 --set golden       # side by side (out/compare/)
```

Change one thing: copy `recipes/v1.toml` to `v2.toml`, edit, run it on `golden`, compare.

| Command | Does |
|---|---|
| `ds ingest [--src DIR]` | Adds new photos to `data/photos.jsonl`, with the detected face |
| `ds set NAME --random N` / `--add ID…` / `--remove ID…` | Makes or edits a photo set in `data/sets/` |
| `ds sets` | Lists the sets |
| `ds sheet NAME` | A contact sheet of a set, labeled with ids, to pick photos |
| `ds run RECIPE --set NAME [--seeds …] [--limit N]` | Runs the stages, skipping cached outputs |
| `ds compare RECIPE… --set NAME` | The photo next to each recipe's sprites, per seed |

`img2pxl.py` is the quick way to try settings on a few photos without the factory.

## Layout

```
recipes/*.toml           versioned settings (in git)
ds/                      the factory: faces, teacher, post, recipe, store, cli
data/                    not in git
  portraits/             source photos
  photos.jsonl           photo registry: id (sha1 of the file), source, size, face
  sets/<name>.txt        photo ids: golden (48 hand-picked, varied), pool, …
  stages/crop/<key>/     face crop for the teacher, and a tight one for the IP-Adapter
  stages/gen/<key>/      the teacher's image per seed, and its timing
  stages/post/<key>/     the 128 px target sprite
out/                     sheets, comparisons, logs (not in git)
```

Each stage's `<key>` is a hash of only the settings that stage depends on, so changing `[post]`
reuses the teacher's images, and adding seeds reuses those already made. Each stage folder has a
`params.json` with the settings that made it.

## Recipes

```toml
seeds = [42, 43, 44, 45]

[crop]          # zoom = 1.9, ref_zoom = 1.2, ref_size = 224
[teacher]       # backend (sd15 | sdxl-fast | sdxl), cond (img2img | canny), strength, face,
                # control, lora, steps, guidance, prompt, neg
[post]          # px = 128, colors = 8
```

Unknown keys are an error, so a typo can't silently fall back to a default.

## Not built yet

Grid snap, automatic checks (scores), the review page, export, and the 4-color knit preview.
