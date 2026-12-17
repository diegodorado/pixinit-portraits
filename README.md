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
uv run fetch_faces.py fairface             # 10,954 labeled photos of ordinary people (CC BY 4.0)
uv run fetch_faces.py ffhq --count 300     # random FFHQ sample, 1024 px (non-commercial)
uv run fetch_faces.py p2a --shards 0 6 12  # ~1,200 celebrity photos (non-commercial)
uv run ds ingest                           # register them all, detect faces
```

Models download from Hugging Face on first use, into `~/.cache/huggingface` (sd15: ~5 GB with
the face adapter; SDXL: ~10 GB more).

## Photo sources

| Source | Photos | People | Size | Labels | License |
|---|---|---|---|---|---|
| `fairface` | 10,954 (validation split; 87k more in train) | Ordinary people on Flickr, balanced by race group, gender and age, babies to 70+ | 448 px, face ~180–340 px | age, gender, race | CC BY 4.0 (commercial use OK, credit needed) |
| `ffhq` | 300 sampled of 70k | Flickr, varied ages, glasses, hats | 1024 px, aligned | none | CC BY-NC-SA 4.0 (non-commercial) |
| `p2a` | 1,211 | Celebrities, mostly young women | 1024 px | none | CC BY-NC 4.0 (non-commercial) |

Only FairFace allows commercial use. None of these is in git (see `.gitignore`).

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
| `ds set NAME --stratify race,gender,age3 --where source=fairface --max-yaw 0.4` | One photo per combination of labels; `--max-yaw` drops heads turned away |
| `ds sets` | Lists the sets |
| `ds sheet NAME` | A contact sheet of a set, labeled with ids, to pick photos |
| `ds run RECIPE --set NAME [--seeds …] [--limit N]` | Runs the stages, skipping cached outputs |
| `ds review RECIPE --set NAME` | A local web page: pick the best result, none is good, or remove the photo |
| `ds compare RECIPE… --set NAME` | The photo next to each recipe's sprites, per seed |

`img2pxl.py` is the quick way to try settings on a few photos without the factory.

## Review

`uv run ds review v1 --set golden-ff` opens a page on `127.0.0.1:8765`. For each photo it shows the
candidates (the 128 px sprite, and a rough 4-yarn preview with rows for the stitch shape), and
records one decision:

- **Pick** the best candidate (`1`–`4`).
- **None is good** (`X`): the photo gets another chance with the next recipe.
- **Remove photo** (`B`) from the dataset, for every recipe; `ds run` skips it from then on.

No confirmations: to change a decision, go back (`←`) and decide again.

The page has the reviewer guide (what makes a good training pair) behind the **Guide** button and
`?`. Decisions go to `reviews/decisions.jsonl`, which is in git: photo ids, keys and verdicts, no
images. The latest decision per photo and teacher counts.

## Layout

```
recipes/*.toml           versioned settings (in git)
reviews/decisions.jsonl  human review decisions (in git)
ds/                      the factory: faces, teacher, post, recipe, store, cli
data/                    not in git
  sources/<source>/      source photos and meta.jsonl (labels), from fetch_faces.py
  photos.jsonl           photo registry: id (sha1 of the file), source, labels, size, face
  sets/<name>.txt        photo ids: golden-ff (42, balanced FairFace), golden-celeb (48), …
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

Grid snap, automatic checks (scores), export, and the real knit preview through pixinit's own
palette and dither (the review page uses a rough k-means stand-in).
