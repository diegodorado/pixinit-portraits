# Licensing: from the photos to pixinit

How licenses pass from the inputs, through the dataset and the model, into pixinit. Written in
December 2026 from the licenses as published; *not legal advice*. Where something is marked
*unsettled*, the law hasn't decided it and we take the cautious reading.

## The decision this rests on

pixinit is open source (MIT) and free: no ads, no paid tier. Nothing here is used commercially.
But open source isn't the same as non-commercial: anyone may fork pixinit and sell it. So the
rules below are about what **we** may do, and about what we must **pass on** to anyone who takes
the dataset or the model.

## The cascade, in short

Licenses flow only through **what is copied or derived**: the photos and labels in the dataset,
the drawings made from them, the model trained on the drawings. Tools that merely run (Python,
OpenCV, PyTorch, our own code) put no terms on their output.

```
photos + labels ──► dataset pairs ──► trained model ──► pixinit
 credit            + teacher terms     + teacher terms     ships the model's
 removal policy      (SD license,        (use restrictions   license and notice;
                     pixel-art LoRA)      pass on)           its code stays MIT
```

| Layer | What it adds | What it requires |
|---|---|---|
| 1. Photos | FFHQ (CC BY 2.0, public domain, CC0, US government only) and FairFace (CC BY 4.0) | Credit each photographer (or FairFace, as a dataset), say what was changed, honor removal requests |
| 2. Labels | FairFace's human labels (CC BY 4.0); CLIP (MIT) trained on them for FFHQ's age and gender | Credit FairFace. CLIP adds nothing |
| 3. Drawings | SD1.5 (CreativeML OpenRAIL-M), PixelArtRedmond 1.5 LoRA (Civitai-style license), LCM-LoRA (OpenRAIL++), IP-Adapter (Apache 2.0) | SD: outputs are ours, but their use can't break the license's use restrictions. Redmond: no selling the images, and derivatives keep its license |
| 4. Model | Trained on the drawings | **A Derivative of the Model under SD's license** (see below): carries SD's use restrictions, plus Redmond's non-commercial terms. Credit to the photographers follows from layer 1 if a model counts as an adaptation of its training photos (*unsettled*) |
| 5. pixinit | Downloads and runs the model in the browser | Ships the model's license next to the weights, and tells users the use restrictions apply. pixinit's own code stays MIT |

## Layer by layer

### 1. Photos

- **FFHQ:** NVIDIA's compilation and its metadata file are CC BY-NC-SA 4.0, but each photo keeps
  its photographer's Flickr license, as FFHQ's README says. We use only photos under CC BY 2.0,
  the Public Domain Mark, CC0 or as US government works (40,842 of 70,000), even though the
  project is non-commercial: it costs nothing and keeps forks clean.
  - **CC BY 2.0 asks for:** the author's name, the work's title if given, the license's link,
    and, for changed versions, credit that says what was done with it. A list of photographers
    is enough; it doesn't have to appear on each image.
  - **Public domain, CC0, US government:** nothing required. We list them anyway.
  - **The facts we copy** from NVIDIA's metadata (author, photo URL, license) are what the photo
    licenses require us to state; the metadata file itself isn't redistributed.
- **FairFace:** a CC BY 4.0 dataset. Credit the dataset (Kärkkäinen and Joo, 2021).
- **People in the photos:** CC licenses cover the photographer's copyright, not the pictured
  person's rights over their image. FFHQ honors removal requests, and so do we: `CREDITS.md` says
  to open an issue, and the photo comes out of the manifest and of any dataset built later.
- **Not used:** FFHQ's CC BY-NC photos (fetched only with `ds fetch --all`, for review), the
  celebrity set `p2a` (CC BY-NC 4.0, and not the app's users), FFHQ-Aging's labels (CC BY-NC-SA
  4.0; replaced by our own, see layer 2).

**Where it's recorded:** `manifest.jsonl` (each photo's license, author and URL),
`CREDITS.md` (generated from it).

### 2. Labels

The teacher's prompt names who is in the photo ("a woman in her fifties"), from age and gender
labels. FairFace's come with it (CC BY 4.0). For FFHQ, `ds label` trains a small classifier on
CLIP embeddings (openai/clip-vit-large-patch14, MIT) with FairFace's labels. So the labels owe
credit to FairFace and nothing more. YuNet (face detection, MIT) adds nothing.

### 3. The drawings: the teacher

| Part | License | Effect on the drawings |
|---|---|---|
| Stable Diffusion 1.5 | CreativeML OpenRAIL-M | "Licensor claims no rights in the Output", but "no use of the output can contravene any provision": the use restrictions (Attachment A: no harm, harassment, deception, medical advice and so on) stay with the drawings |
| PixelArtRedmond 1.5V LoRA | Civitai-style: no credit needed, derivatives allowed, commercial use "Rent" only (no selling generated images), derivatives under the same license | Fine for non-commercial use. Anything published from it must say: not for selling the images |
| LCM-LoRA | OpenRAIL++ | Like SD's |
| IP-Adapter Plus Face | Apache 2.0 | Nothing |

The alternative teacher being tested, SDXL with **PixelArtRedmond SDXL** (CreativeML OpenRAIL-M),
removes the non-commercial term; SD's use restrictions stay either way.

### 4. The model

SD's license defines "Derivatives of the Model" to include "any other model which is created
or initialized by transfer of patterns of the weights, parameters, activations or output of the
Model … including … methods based on the generation of synthetic data by the Model for training
the other model". Our student is exactly that. So:

- **Its license must include SD's use restrictions** as an enforceable part (paragraph 4), and
  give recipients a copy of the license.
- **Users must be required to follow them** (paragraph 5). "Distribution" includes web access, so
  this reaches pixinit's users.
- **The Redmond LoRA's terms** (no selling images, same license for derivatives) apply too, as
  long as the SD1.5 teacher is used.
- **Credit to the photographers:** whether a model is an adaptation of its training photos is
  *unsettled*. The model card links to `CREDITS.md`, which covers it either way.

**The license the model is published under:** CreativeML OpenRAIL-M (carrying the use
restrictions), with an added non-commercial clause while the teacher is SD1.5 with Redmond 1.5V,
and a pointer to the credits. The training code (ours, PyTorch BSD, ONNX Runtime MIT) adds
nothing.

### 5. pixinit

pixinit's code stays MIT: the model is a separate file with its own license, like a font or an
image asset. What pixinit must do when it ships the model:

1. Keep the model's license next to the weights (and link it where the weights are downloaded).
2. Tell users, where the portrait feature is, that the model's use restrictions apply, and link
   the credits. One line and two links is enough.
3. Not remove the restrictions for forks: a fork that sells portraits would break the Redmond
   terms; a fork that uses it for harm would break SD's. That's on the fork, as long as the
   license travels with the weights.

## What would make it simpler

- **Teacher on PixelArtRedmond SDXL** (being compared): no non-commercial clause anywhere; SD's use
  restrictions remain, as with any Stable Diffusion teacher.
- **Our own style LoRA** trained on pixel art with clear rights: the same, and a style of our own.
- A teacher without OpenRAIL terms (e.g. an Apache 2.0 image model) would drop the use
  restrictions too; none tested is good enough yet.

## Checklist for publishing

- [ ] Dataset card: sources and licenses (this file's layer 1–3), `CREDITS.md`, removal policy,
      the teacher and its licenses, the license of the pairs (non-commercial while SD1.5 +
      Redmond 1.5V).
- [ ] Model card: training dataset and version, the license (OpenRAIL-M with its use
      restrictions, plus non-commercial while SD1.5 + Redmond 1.5V), link to `CREDITS.md`.
- [ ] pixinit: the model's license next to the weights, one line in the portrait feature linking
      the license and the credits.
