# Portrait to pixel art: research notes

Notes from December 2026 on turning a face photo into a game-style pixel-art portrait that can
be knitted in [pixinit](https://github.com/diegodorado/pixinit) (2–4 colors, stitches 1.5× taller than wide). Moved here
from pixinit's `docs/`: this repo builds the dataset and the model, and pixinit only uses the
model. Where a fact is marked *unverified*, check it before relying on it. Licensing has its own
document: [LICENSING.md](LICENSING.md).

## Where pixinit is

pixinit's portrait mode (`src/portrait.ts`, `src/portrait-detect.ts` there) is a filter, not a re-drawing. Steps:

1. MediaPipe finds the face (BlazeFace) and cuts out the person (selfie segmenter).
2. The frame is set around the face.
3. Contrast is boosted and the image is sharpened at stitch scale.
4. A palette is picked, weighted toward the face.
5. Single stray stitches are cleaned up.

The eyes come out well, but the framing is not right yet. The result is a lower-resolution photo,
not a drawn portrait.

## The target look

The reference was a pair supplied by the author: a real photo, and a pixel-art portrait made
from it (not committed, since it shows a real person). What makes the portrait read as that
person:

- the head shape and hairline (bald top with a highlight, thin hair at the sides)
- the glasses (thick dark frames, white eyes, dark pupils)
- the skin tone, with a darker tone for the stubble along the jaw
- a dark outline, flat color regions, and one or two shading tones per region

The portrait added headphones and a different T-shirt, with garbled printed text. Garbled text is
typical of a large image model, so the reference was most likely made by asking one to turn the
photo into a pixel-art game character. That makes it a re-drawing: the model keeps what makes
the person recognizable and invents the rest.

### Grid experiment on the reference

A small script found the pixel grid and rebuilt the image one stitch per art pixel:

- **Finding the grid:** sum the brightness jumps between neighboring columns (and rows). Then try
  each period from 4 to 24 pixels and each offset, and keep the one where the grid lines carry the
  most edge energy.
  - The art pixels are square, so the column period is reused for rows and only the row offset is
    searched. Searching rows alone picked double the period.
- **Result:** a period of 9.8 pixels on a 640×640 JPEG, so 65×64 cells, almost exactly the
  64×64 default. Each cell takes the median color of its central half.
- **Reduced to 4, 3 and 2 colors** with the app's own `indexImage`, the face still reads, even
  at 2. But the blurred photo background uses up about half the colors. A flat background (from
  the prompt, or by cutting the person out) would free them for skin shading or the eye whites.
- **Stitch shape:** square art pixels knitted 1:1 come out 1.5× too tall. A 64×64 image should
  become about 64×43 rows, or be generated already squashed.

Finding the grid is useful on its own, as a way to import pixel art at any scale (screenshots,
upscaled sprites), whatever we choose for the portrait itself.

## Options for the re-drawing

Constraints from the author: desktop only, at most about 200 MB of download, and training on
their own machines (an M1 Mac or an RTX 3080 with 10 GB of VRAM).

1. **Diffusion in the browser** (a Stable Diffusion Turbo class model plus a pixel-art LoRA, on
   WebGPU). It works in principle: Microsoft showed SD Turbo in ONNX Runtime Web at under a second
   on an RTX 4090. But it is 1–2 GB, over budget. Likeness is also weak: stay close to the photo
   and it looks like a filter, push the style and the person drifts. **Ruled out.**
2. **A small image translation model we train** (a pix2pix / U-Net generator), run with ONNX
   Runtime Web on WebGPU.
   - **Size and speed:** roughly 15–50 MB at half precision, well under a second per portrait.
   - **Likeness:** it reshapes the photo rather than inventing an image, so shape and features
     carry through.
   - **Knitting fit:** it can be trained to output stitches directly (for example 128×85: 128
     wide, rows corrected for the stitch shape, flat background, few colors), with no grid step.
   - **Cost:** a corpus of pairs and a training run. **The recommended path.**
3. **An existing pixelization model.** There is published research on photo-to-pixel-art with
   control over the cell size; one HF dataset was made with the `WuZongWei6/Pixelization` code.
   It is not specialized for faces. *Unverified:* its license, and whether it exports to ONNX.

WebGPU is on by default in Chrome and Edge 113+ on desktop. A data point for the size of this kind
of model: a fast style transfer network (a feed-forward image-to-image model) ran at about 3 fps at
720p on an RTX 3070 with ONNX Runtime Web on WebGPU. A single 256×256 portrait is far cheaper.

## Training data

No public dataset pairs real face photos with drawn-looking pixel portraits. The closest ones:

- [ocdbytes/pixl-data](https://huggingface.co/datasets/ocdbytes/pixl-data): photo → pixel art
  pairs, but general photos, and the targets are 32×32 automatic pixelations with 24 colors.
- [nullHawk/anime-pixel-art-2](https://huggingface.co/datasets/nullHawk/anime-pixel-art-2):
  anime faces put through a pixelization model.
- [murali1729S/portrait_2_avatar](https://huggingface.co/datasets/murali1729S/portrait_2_avatar):
  real portraits paired with anime avatars, not pixel art.
- [Lifesim Bachelorette Portrait Style](https://comfy.icu/models/268724/Lifesim-Bachelorette-Portrait-Style):
  a LoRA trained on about 400 game portraits at 128×128, without photos.
- Nothing found for `yangyi-fdu/stardew-pixel-portrait` (the Stardew-style model looked at
  earlier).

So the pairs have to be made: face photos, run through a large "teacher" model with one fixed
style prompt, then snapped to the grid.

### Face photos

- [FFHQ](https://github.com/NVlabs/ffhq-dataset): 70,000 aligned, varied faces (ages, glasses,
  beards), 1024 px. The best input tried so far. NVIDIA's compilation and metadata are CC BY-NC-SA,
  but each photo keeps its own Flickr license, recorded in FFHQ's metadata: 40,842 are CC BY 2.0,
  public domain, CC0 or US government work, so they allow commercial use (with credit, for CC BY).
  We sample only those, and keeps each photo's author and URL. Age and gender come from
  `ds label`: CLIP embeddings with a classifier trained on FairFace's labels. (FFHQ-Aging has
  labels for FFHQ, but they are CC BY-NC-SA.)
- [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace): CC BY 4.0, balanced by race
  group, gender and age, but small (448 px) and often crowded or blurry: about 10% pass the
  portrait filter.
- Celebrity portraits (portrait_2_avatar): non-commercial, and not the app's users. Dropped.
- Tried and dropped: [ffhq_cc](https://huggingface.co/datasets/kilmoretrout/ffhq_cc) is masked
  faces only, with no hair or background.

Input quality matters as much as the teacher. In the first reviews most removals were bad inputs:
two faces, blur, a turned or tilted head, black fill from rotation, black-and-white photos.
The portrait filter (`ds/quality.py`) now rejects those before generating.

### Teacher candidates

- **SD1.5 img2img + pixel-art LoRA + IP-Adapter face** (the current teacher, `recipes/v*.toml`):
  SD1.5 at 512 px, the PixelArtRedmond LoRA, LCM-LoRA for 6 steps, img2img from the photo at
  strength 0.5, and IP-Adapter Plus Face (CLIP-based, no InsightFace) at 0.6 to hold the
  likeness. About 6 s per portrait on the M1; *estimated* under 1 s on the 3080. On 20 celebrity
  photos, 18 came out usable. Weak spots: bright lipstick turns hot pink at 8 colors, and skin
  sometimes comes out lighter. Because it starts from the photo, the drawing stays lined up with
  it, which suits a paired image-to-image student. The LoRA's license allows non-commercial use
  of the images only (see LICENSING.md).
- **SDXL img2img + PixelArtRedmond SDXL + IP-Adapter face** (`sdxl-redmond` backend): the same
  author's LoRA for SDXL, under CreativeML OpenRAIL-M, so no non-commercial clause. About 160 s
  per image on the M1 with the face adapter, so it is tuned on the 3080.
- [Pixa/face-to-pixel-art-sdxl](https://huggingface.co/Pixa/face-to-pixel-art-sdxl): a Gradio app
  (code only, no weights, no downloads yet) that turns a face photo into LucasArts adventure-game
  pixel art, close to the reference. SDXL with InstantID, IP-Adapter and a depth ControlNet at
  20 steps: *estimated* 25–40 s per portrait on the 3080 (it has to offload at 10 GB). InstantID's
  face model (InsightFace `antelopev2`) is licensed non-commercial only. It redraws the face
  rather than starting from the photo, so the pairs line up less well.
- **Qwen-Image-Edit:** open weights (community copies say Apache 2.0; check the official repo). On
  10 GB it needs a low-bit quantization plus offloading to system RAM: published GGUF files
  recommend 16 GB or more ([1](https://huggingface.co/badgame/qwen-image-edit-gguf),
  [2](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF),
  [3](https://bestllmfor.com/guide/qwen-image-edit-comfyui-local/),
  [4](https://civitai.com/models/2247803/qwen-image-edit-2511)). It would be slow.
- **A cloud image-editing model** (Gemini, OpenAI): most likely what made the reference, and the
  best quality, at a few cents per image. *Unverified:* whether their terms allow using the outputs
  for training.

The style prompt should say to keep the person's own clothes and to add no accessories. A teacher
that invents things at random teaches a small model a blurry average of them.

## Dithering

The app's import already dithers (`src/dither.ts`: ordered and error diffusion in OKLab, with the
outline and the face's features kept undithered). It belongs after the model, not in the
training data:

- **It depends on the yarns.** Dithering spreads two yarns to stand for a tone between them, so it
  can only run once the 2–4 yarns are picked. Dithered targets would bake in one palette.
- **It works at stitch scale.** It has to run on the final grid, after the 1.5× stitch
  correction. Dither patterns made on square pixels and then squashed come out uneven.
- **Small models can't learn it.** A dither is high-frequency texture with no single right answer;
  trained on it, a small image-to-image model averages it into mush. Flat regions are easy.

What the data does need, for dithering to work later, is the **in-between tones**: the student
should output enough colors (about 8–16) with shading ramps for the dither to render. Crushed to 4
colors early, there is nothing left between the yarns.

Judging candidates as a simulated 4-color knit was considered and dropped: pixinit's own
preprocessing and dithering improve on the 8–16 color image, so a simulated preview misleads.

## Plan

### The student's output

128×128 square pixels with about 8–16 colors and a flat background. The app's existing steps then
make it knittable: the stitch-shape squash, palette and yarn match, dither, cleanup. This is easier
to learn than 4-color stitches, and the data stays useful if the knitting steps change.

### The dataset factory

Generating the pairs takes the most work: small batches, checks by eye and by script, retuning,
comparing before and after. So it is a pipeline of cached stages (see the README for commands):

```
photos      fetch from the manifest, dedupe, detect the face, measure it as a portrait input
crops       face crop and face reference image
gen         the teacher, N seeds per photo (the expensive step)
post        grid snap (to do), 128×128, palette
scores      automatic checks, one JSON per pair (to do)
reviews     pick the best of N, none, or remove the photo (reviews/decisions.jsonl);
            then rate the final pairs 1-5 (to do)
export      a frozen train / val / test split with a manifest and credits (to do)
```

- **Recipes:** each run is a versioned settings file. Each stage's output is kept under the photo
  and a hash of only the settings that stage uses, so a palette change does not regenerate, and
  every version stays around to compare.
- **A golden set:** about 50 hand-picked, varied photos (glasses, beards, age, skin tones, angles).
  A recipe change runs there first, side by side with the previous recipe. The bulk set runs only
  when a recipe wins.
- **Automatic checks:** a face found in the output; the eyes and mouth where they are in the photo
  (alignment matters for training); likeness by CLIP image similarity; skin tone kept; no
  saturated magenta; how regular the pixel grid is (the grid finder above); background flatness.
  No 4-color knit preview: the app's own preprocessing and dithering improve on the 8–16 color
  image, so a simulated preview misleads.
- **Review page:** a local page with the photo and its N candidates, keyboard driven. A second view
  puts two recipes side by side on the golden set.
- **Rating view (to do):** the photo next to the final 128 px sprite, one key from 1 to 5, about
  2 s a pair. Ratings filter (train on 3 and up), weight the loss, pick the best for a final
  fine-tune, and, rating the student's own outputs, measure the model against the teacher.

### Steps

**Status (2026-12-20).** The teacher is v8 (v7's cute prompt and facial-hair labels, strength
0.6, flat-shading prompt): 86–87% of drawn photos accepted (batches 3–5), and none removed in
review since Claude's photo screen started. 356 reviewed pairs from v7 and v8 (12% of 3,000);
`ds preview` shows them with stats and a projection. The pilot student (above) confirmed the
approach; real training waits for the 3080 and about 1,000 pairs.

**Next:**

1. Finish the FFHQ download (`uv run python fetch_faces.py ffhq --count 13000`: it skips photos
   already here), then `ds ingest`, `ds label --source ffhq`, `ds label --source ffhq
   --facial-hair`, `ds quality`, and commit the manifest and credits.
2. Move all processing to the 3080 (Linux; `uv sync` gets CUDA torch). Copy `data/` (about 3 GB):
   stage folders are keyed by settings, not machine, so nothing reviewed is redrawn. The 3080 is
   the home of `data/` from then on: don't draw on both machines. Measure seconds per drawing
   there (estimated about 1 s; the M1 takes 8.8 s).
3. Keep making batches: 110 candidates → photo screen → 80 drawn → drawing screen → human review.
   On the 3080 batches can be bigger.
4. Back up the reviewed images (the private Hugging Face dataset repo), since they can't be
   regenerated exactly.
5. At about 1,000 curated pairs: draw unreviewed photos for pretraining, then the
   pretrain-vs-scratch comparison; palette output; test in pixinit.

Seed 44 is picked least in every v8 batch (8–10 of about 68); if that holds, swap it for a fresh seed.

| Step | What | Rough effort |
|---|---|---|
| 1. Now | Tune the teacher until about 80% of drawings are accepted on the golden sets; compare SDXL with PixelArtRedmond SDXL | 2–3 more review rounds |
| 2 | Grid snap, automatic checks (palette size, alignment, face present), export format (photo 256 px → target 128 px) with credits, the rating view | 1–2 sessions |
| 3 | Pilot dataset: about 700 FFHQ photos on the 3080 (2,800 drawings, a few hours), all picked and rated by hand, giving about 500 pairs | compute, plus about 2 h of review |
| 4 | **First student:** a small pix2pix U-Net (5–15M parameters), L1 + PatchGAN loss, on the 3080 (1–2 h). ONNX at fp16, roughly 10–30 MB. Run in a bare page with onnxruntime-web on WebGPU | 1–2 sessions |
| 5 | Scale to about 3,000 pairs, all reviewed by hand (about 4,000 photos, 6–9 h over several sessions), retrain, test on real selfies, iterate | ongoing |
| 6 | Wire it in behind the portrait button: face detection, crop and background removal in the browser, then the model, then the existing preprocessing and dithering. Host the weights outside git | 1–2 sessions |

**When to train first:** at about 500–1,000 accepted pairs. The original pix2pix learned usable
results from 400 pairs, and flips, small shifts and color jitter stretch the data. The first
training checks the whole path (export, training, ONNX, the browser), not quality: its failures
show which data problems matter. A good model needs about 3,000–5,000 pairs.

**What matters more than the count:**

1. **One consistent style.** A teacher drawing in several styles teaches the student a blurry
   average.
2. **Alignment.** pix2pix learns pixel to pixel, so the drawing must line up with the photo;
   img2img at strength 0.5 keeps the geometry.
3. **Clean targets.** The teacher's output is not on a true 128 px grid: grid snap before export.
4. **Inputs like the app's.** FFHQ is aligned Flickr photos; users upload phone selfies. The
   browser must crop exactly as training did (YuNet is ONNX, so the same detector can run in the
   browser), and the test set needs real selfies.
6. **No background on either side (from v6).** The pair is the person on flat gray #808080
   (BiRefNet cutout) → the drawing on the same gray. The student never sees a background, so
   pixinit removes it before the model: a small in-browser person segmenter (for example
   MediaPipe's selfie segmenter, Apache 2.0), then the same flat gray. The untouched crop and the
   mask are kept in the crop stage, so switching to real-photo inputs later needs no regeneration.
5. **Diversity:** ages, skin tones, glasses, beards, hats, lighting.

**Review:** every pair is reviewed by hand, up to about 3,000: a clean, consistent dataset matters
more than a big one for a small model. Picks go first (which drawing, if any), then ratings of the
final sprite. The picks would also train an automatic seed picker, if it ever has to scale past
hand review.

**Claude screens twice: the photos before drawing, the drawings before review.** Wrongly
removed photos or drawings cost nothing (there are plenty), so both screens are strict: anything
that smells goes.

1. `ds set` picks about 110 photos, and `ds run RECIPE --set NAME --crop-only` crops and cuts them out.
2. **Photo screen.** Claude looks at the photo and its cutout and removes what would spoil the pair:
   hands or objects on the face (microphones, phones), a second face, a bad cutout, bad lighting,
   looking down, face paint or costumes, children under 10. Each goes to reviews/decisions.jsonl
   as `ds remove ID --by claude --note TEXT`.
3. The set is trimmed to 80 and drawn.
4. **Drawing screen.** Claude looks at each photo with its four drawings and drops single drawings
   that add something the person doesn't have (glasses, a mustache or beard, earrings, makeup),
   change hair or skin a lot, or are broken. `ds drop RECIPE ID SEED... --note TEXT` writes
   reviews/drops.jsonl; dropped drawings don't show in the review. When all four go, the photo
   counts as none good (a `by: claude` decision).
5. The human reviews what is left (R and T still remove photos).

Fine likeness and taste stay human: in a blind test on round5 (v6), Claude found 9 of the 11
photos the human removed but only 1 of the 8 photos where no drawing was good.

**Pilot student (2026-12-20).** `train/pilot.py`: a 3.1M-parameter U-Net (12.6 MB ONNX in fp32),
trained on the M1 from 296 picked pairs, tested on 28 held-out photos.

- L1 loss alone at 64 px (4 min): the right colors and framing but muddy, a smoothed photo.
- L1 + PatchGAN at 128 px (22 min): crisp edges, outlines, reads as pixel art; likeness mostly
  kept (glasses, mustaches, hats, skin and hair). Speckle noise in hair, worse after reducing to 8
  colors; sunglasses and white hats fail.
- The test error stops improving around epoch 50 while the training error keeps falling: the
  limit is data, not the model.

Lessons for the real training: keep the GAN loss; predict one of 8 palette colors per pixel instead
of RGB (clean by design); more hard cases (sunglasses, hats).

**Training plan: pretrain on unreviewed drawings, fine-tune on the curated pairs.** Curated pairs
are slow (human review); unreviewed teacher drawings are nearly free on the 3080.

1. **Pretrain** on thousands of unreviewed drawings of screened photos. They teach the general
   skill (faces, hair, glasses, beards, hats, skin tones, lighting into flat pixel shapes), which
   needs variety more than polish. Most teacher errors vary by seed and average out; drawings the
   human rejected are left out. Each pass uses one random drawing per photo, since four different
   answers for one input teach a blurry average.
2. **Fine-tune** on the curated pairs (later weighted by rating): they set the final taste (cute,
   likeness, real pixel art), and go much further from a model that already knows faces.
3. **Check, don't assume:** train on the same curated pairs from scratch and with pretraining, and
   compare them on the same held-out test sheet. If pretraining doesn't clearly win, drop it.

This waits for the 3080 and about 1,000 curated pairs; until then the M1 keeps making batches.

**Where things live:** the code, recipes, manifest, credits, sets and review decisions in this
repo on GitHub; the dataset pairs and the trained model in Hugging Face repos, private until
published. The images are not reproducible from the repo alone: seeds use a CPU generator, but
fp16 kernels differ between the M1 (MPS) and the 3080 (CUDA) and between library versions, so a
regenerated drawing is close to, not the same as, the one reviewed. The reviewed crops, drawings
and sprites are the dataset and must be backed up, not regenerated. Each records the version of the one before it (dataset card: git commit and recipe;
model card: dataset version; pixinit: model version).

**Licensing:** see [LICENSING.md](LICENSING.md). In short: credit the photographers, honor
removal requests, and ship the model with SD's use restrictions (and a non-commercial clause while
the teacher uses PixelArtRedmond 1.5V).

Open question: whether the 3080 is reachable from the development machine or runs scripts by hand.
