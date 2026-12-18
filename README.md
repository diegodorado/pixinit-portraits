# pixinit-portraits

A dataset factory: face photos in, pairs of photo and pixel-art portrait out, to train a small
image-to-image model that runs in the browser for [pixinit](../pixinit) (knitting patterns).
The plan and the reasoning are in `../pixinit/docs/portrait-to-pixel-art.md`.

A large "teacher" model (Stable Diffusion with a pixel-art LoRA) draws each portrait; the factory
makes that repeatable and cheap to retune: cached stages, versioned recipes, a fixed golden set to
compare recipes on.

Background and plan: [docs/portrait-to-pixel-art.md](docs/portrait-to-pixel-art.md) (research
notes, moved from pixinit). Licensing, from the photos to pixinit:
[docs/LICENSING.md](docs/LICENSING.md).

## Setup

```sh
uv sync                                    # Python 3.12; torch picks MPS on a Mac, CUDA on Linux
uv run fetch_faces.py fairface             # 10,954 labeled photos of ordinary people (CC BY 4.0)
uv run fetch_faces.py ffhq --count 300     # random FFHQ sample, 1024 px, commercially usable only
uv run fetch_faces.py p2a --shards 0 6 12  # ~1,200 celebrity photos (non-commercial)
uv run ds ingest                           # register them all, detect faces
```

Models download from Hugging Face on first use, into `~/.cache/huggingface` (sd15: ~5 GB with
the face adapter; SDXL: ~10 GB more).

## Photo sources

| Source | Photos | People | Size | Labels | License |
|---|---|---|---|---|---|
| `fairface` | 10,954 (validation split; 87k more in train) | Ordinary people on Flickr, balanced by race group, gender and age, babies to 70+ | 448 px, face ~180–340 px | age, gender, race | CC BY 4.0 (commercial use OK, credit needed) |
| `ffhq` | sampled from 70k | Ordinary people on Flickr, varied ages, glasses, hats; the best input so far | 1024 px, aligned | age, gender, glasses (FFHQ-Aging); license, author, photo URL | Per photo: 40,842 are CC BY 2.0, public domain, CC0 or US government work, and the fetcher samples only those by default. NVIDIA's compilation is CC BY-NC-SA 4.0 |
| `p2a` | 1,211 | Celebrities, mostly young women; not the app's users | 1024 px | none | CC BY-NC 4.0 (non-commercial) |

FairFace and the open-licensed FFHQ photos allow commercial use, with credit to the
photographers (FFHQ's `author` and `photo_url`, kept per photo). `ds set --where use=commercial`
keeps only those. FairFace photos are small and often crowded, so few pass `--portrait`: FFHQ is
the main source. None of these is in git (see `.gitignore`).

## On a new machine

```sh
git clone https://github.com/diegodorado/pixinit-portraits && cd pixinit-portraits && uv sync
uv run ds fetch          # downloads the manifest's commercially usable photos, same ids as here
uv run ds fetch --all    # plus the non-commercial ones (review only, never training)
```

## What's kept where

In git: code, recipes, `reviews/decisions.jsonl`, `sets/`, `manifest.jsonl` (every fetchable
photo: id, source, file, commercial or not, labels and credit) and `CREDITS.md` (generated from it). They hold ids and verdicts, never
images, and they're the human work: the curation and the review. Everything in `data/` can be
rebuilt: photos and the registry with `ds fetch`, and generated images with
`ds run` (photo ids are content hashes, and decisions are keyed by recipe and seed).

## Workflow

```sh
uv run ds sheet golden-ff                  # see a set (out/sheets/golden-ff.png)
uv run ds run v2 --set golden-ff           # crop -> teacher -> post, only what's not cached
uv run ds review v2 --set golden-ff        # pick the best per photo, in the browser
uv run ds stats                            # acceptance per recipe and set
uv run ds compare v1 v2 --set golden-ff    # side by side (out/compare/)
```

The loop: copy the best recipe, change one thing, run it on the golden sets, review, and compare
acceptance with `ds stats`. Rejected photos come back for every new recipe; removed ones don't.

| Command | Does |
|---|---|
| `ds ingest [--src DIR]` | Adds new photos to `data/photos.jsonl`, with the detected face |
| `ds set NAME --random N` / `--add ID…` / `--remove ID…` | Makes or edits a photo set in `data/sets/` |
| `ds set NAME --stratify race,gender,age3 --where source=fairface --max-yaw 0.4` | One photo per combination of labels; `--max-yaw` drops heads turned away |
| `ds set NAME … --portrait` | Only good portrait inputs: one clear, sharp, front-facing face (`ds/quality.py`) |
| `ds quality [--redo]` | Measures photos as portrait inputs (ingest does it for new photos) |
| `ds sets` | Lists the sets |
| `ds sheet NAME` | A contact sheet of a set, labeled with ids, to pick photos |
| `ds run RECIPE --set NAME [--seeds …] [--limit N]` | Runs the stages, skipping cached outputs |
| `ds review RECIPE --set NAME` | A local web page: pick the best result, none is good, or remove the photo |
| `ds stats [RECIPE…]` | Review results per recipe and set: picked, none is good, removed, still open, acceptance rate |
| `ds compare RECIPE… --set NAME` | The photo next to each recipe's sprites, per seed |

`portrait.py` is the quick way to try settings on a few photos without the factory.

## Review

`uv run ds review v1 --set golden-ff` opens a page on `127.0.0.1:8765`. For each photo it shows each
candidate twice: the teacher's drawing (judged; decisions are keyed to it) and below it today's
128 px sprite (the shrink step will change, so a flaw only there isn't a reason to reject). It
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
sets/<name>.txt          photo sets, ids only (in git): golden-ff (42, balanced FairFace), golden-celeb (48), pool
ds/                      the factory: faces, teacher, post, recipe, store, cli
data/                    not in git
  sources/<source>/      source photos and meta.jsonl (labels), from fetch_faces.py
  photos.jsonl           photo registry: id (sha1 of the file), source, labels, size, face,
                         portrait measurements (ds quality)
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

Grid snap, automatic checks (scores), and export.
