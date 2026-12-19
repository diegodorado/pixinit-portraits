"""The teacher: Stable Diffusion + pixel-art LoRA, from a face crop to a pixel-art image.

Backends:
  sdxl       SDXL + Pixel Art XL, 1024px, 25 steps (original notebook)
  sdxl-fast  same + LCM-LoRA, ~6 steps
  sd15       SD1.5 + PixelArtRedmond + LCM-LoRA, 512px, ~6 steps (cheapest)

Conditioning:
  canny      ControlNet on the face's edges
  img2img    start from the photo itself; no ControlNet, keeps colors/identity

face > 0 adds IP-Adapter Plus Face (CLIP-based): a tight face crop steers identity.
"""

import gc
import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

PROMPT = (
    "pixel art, 16-bit retro game character sprite portrait, clean flat colors, "
    "simple pixel eyes, closed mouth, dark 1px outline, "
    "minimalist cute game avatar, plain light background"
)
NEG = (
    "photorealistic, realistic, smooth, blurry, 3d render, wrinkles, detailed skin, "
    "hat, cap, blue eyes"
)


@dataclass(frozen=True)
class Backend:
    family: str  # "sdxl" | "sd15"
    base: str
    controlnet: str
    loras: tuple[tuple[str, str | None], ...]  # (repo, weight_name); the first is the style LoRA
    size: int
    steps: int
    guidance: float
    lcm: bool = False
    prompt_prefix: str = ""
    ip_adapter: tuple[str, str] = ("models", "ip-adapter-plus-face_sd15.safetensors")
    vae: str | None = None


PIXEL_XL = ("nerijs/pixel-art-xl", "pixel-art-xl.safetensors")
SDXL_FACE = ("sdxl_models", "ip-adapter-plus-face_sdxl_vit-h.safetensors")
BACKENDS = {
    "sdxl": Backend(
        family="sdxl",
        base="stabilityai/stable-diffusion-xl-base-1.0",
        controlnet="diffusers/controlnet-canny-sdxl-1.0",
        vae="madebyollin/sdxl-vae-fp16-fix",
        loras=(PIXEL_XL,),
        size=1024, steps=25, guidance=7.5,
        ip_adapter=SDXL_FACE,
    ),
    "sdxl-fast": Backend(
        family="sdxl",
        base="stabilityai/stable-diffusion-xl-base-1.0",
        controlnet="diffusers/controlnet-canny-sdxl-1.0",
        vae="madebyollin/sdxl-vae-fp16-fix",
        loras=(PIXEL_XL, ("latent-consistency/lcm-lora-sdxl", None)),
        size=1024, steps=6, guidance=1.0, lcm=True,
        ip_adapter=SDXL_FACE,
    ),
    # The same author's pixel-art LoRA as sd15's, for SDXL, under CreativeML OpenRAIL-M (outputs
    # usable commercially). sd15's LoRA has a Civitai license without "sell generated images".
    "sdxl-redmond": Backend(
        family="sdxl",
        base="stabilityai/stable-diffusion-xl-base-1.0",
        controlnet="diffusers/controlnet-canny-sdxl-1.0",
        vae="madebyollin/sdxl-vae-fp16-fix",
        loras=(("artificialguybr/PixelArtRedmond", "PixelArtRedmond-Lite64.safetensors"),
               ("latent-consistency/lcm-lora-sdxl", None)),
        size=1024, steps=6, guidance=1.0, lcm=True,
        ip_adapter=SDXL_FACE,
        prompt_prefix="Pixel Art, PixArFK, ",
    ),
    "sd15": Backend(
        family="sd15",
        base="stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet="lllyasviel/control_v11p_sd15_canny",
        loras=(
            ("artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5",
             "PixelArtRedmond15V-PixelArt-PIXARFK.safetensors"),
            ("latent-consistency/lcm-lora-sdv1-5", None),
        ),
        size=512, steps=6, guidance=1.0, lcm=True,
        prompt_prefix="pixel art, PixArFK, ",
    ),
}


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _quiet() -> None:
    """Silence the libraries' progress bars and load-time warnings (they bury our own output)."""
    import os
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="peft")
    import diffusers
    import transformers

    diffusers.utils.logging.set_verbosity_error()
    diffusers.utils.logging.disable_progress_bar()
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()


def load_pipe(be: Backend, cond: str, device: str, lora_scale: float, face: float):
    _quiet()
    import diffusers as d

    dtype = torch.float32 if device == "cpu" else torch.float16
    kw: dict = dict(torch_dtype=dtype, variant="fp16", use_safetensors=True)
    if be.vae:
        kw["vae"] = d.AutoencoderKL.from_pretrained(be.vae, torch_dtype=dtype)
    if be.family == "sd15":
        kw.update(safety_checker=None, requires_safety_checker=False)

    if cond == "canny":
        kw["controlnet"] = d.ControlNetModel.from_pretrained(
            be.controlnet, torch_dtype=dtype, variant="fp16", use_safetensors=True
        )
        cls = d.StableDiffusionXLControlNetPipeline if be.family == "sdxl" else d.StableDiffusionControlNetPipeline
    else:
        cls = d.StableDiffusionXLImg2ImgPipeline if be.family == "sdxl" else d.StableDiffusionImg2ImgPipeline
    pipe = cls.from_pretrained(be.base, **kw)

    if be.lcm:
        pipe.scheduler = d.LCMScheduler.from_config(pipe.scheduler.config)

    names, weights = [], []
    for i, (repo, weight_name) in enumerate(be.loras):
        name = f"lora{i}"
        pipe.load_lora_weights(repo, weight_name=weight_name, adapter_name=name)
        names.append(name)
        weights.append(lora_scale if i == 0 else 1.0)
    pipe.set_adapters(names, adapter_weights=weights)
    # Bake LoRAs into the weights: no per-step LoRA overhead.
    pipe.fuse_lora(adapter_names=names)
    pipe.unload_lora_weights()

    # No attention slicing: diffusers can't load the IP-Adapter over sliced processors (and
    # slicing after the load drops the IP-Adapter's). SDXL fits in 16 GB on MPS without it.
    if face > 0:
        # Both the sd15 and the "vit-h" SDXL face adapters use the ViT-H encoder in models/.
        subfolder, weight_name = be.ip_adapter
        pipe.load_ip_adapter("h94/IP-Adapter", subfolder=subfolder, weight_name=weight_name,
                             image_encoder_folder="models/image_encoder", torch_dtype=dtype)
        pipe.set_ip_adapter_scale(face)

    if device == "cuda" and be.family == "sdxl":
        pipe.enable_model_cpu_offload()  # SDXL doesn't fit fully in 10 GB VRAM
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def canny(rgb: np.ndarray) -> Image.Image:
    smooth = cv2.bilateralFilter(rgb, 9, 75, 75)
    edges = cv2.Canny(smooth, 70, 150)
    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def free(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


@dataclass
class TeacherParams:
    backend: str = "sd15"
    cond: str = "img2img"
    strength: float = 0.5  # img2img: how far to move from the photo
    control: float = 0.55  # canny: controlnet_conditioning_scale
    face: float = 0.6  # IP-Adapter face scale (0 = off)
    lora: float = 1.0
    steps: int | None = None  # default per backend
    guidance: float | None = None  # default per backend; <= 1 ignores neg
    prompt: str = PROMPT
    neg: str = NEG
    # Where the {who} labels come from (see labels.py). Not used to generate: it's only here so a
    # change of labels gets its own cache key. Left out of the key when empty (recipes v1-v3).
    labels: str = ""


class Teacher:
    """A loaded pipeline: call generate() once per crop and seed."""

    def __init__(self, p: TeacherParams, device: str | None = None):
        if p.backend not in BACKENDS:
            raise ValueError(f"unknown backend {p.backend!r}; one of {list(BACKENDS)}")
        if p.cond not in ("canny", "img2img"):
            raise ValueError(f"unknown cond {p.cond!r}")
        self.p = p
        self.be = BACKENDS[p.backend]
        self.device = device or pick_device()
        self.steps = p.steps or self.be.steps
        self.guidance = p.guidance if p.guidance is not None else self.be.guidance
        self.pipe = load_pipe(self.be, p.cond, self.device, p.lora, p.face)

    @property
    def size(self) -> int:
        return self.be.size

    def generate(self, crop_rgb: np.ndarray, ref_rgb: np.ndarray | None, seed: int,
                 who: str = "a person", neg_extra: str = "") -> Image.Image:
        """crop_rgb: the face crop at self.size; ref_rgb: the tight face crop for the IP-Adapter;
        who: fills {who} in the prompt (see prompt.py)."""
        p = self.p
        kw = dict(
            prompt=self.be.prompt_prefix + p.prompt.replace("{who}", who),
            negative_prompt=p.neg + (", " + neg_extra if neg_extra else ""),
            guidance_scale=self.guidance,
            # CPU generator: reproducible seeds regardless of device.
            generator=torch.Generator("cpu").manual_seed(seed),
        )
        if p.face > 0:
            kw["ip_adapter_image"] = Image.fromarray(ref_rgb)
        if p.cond == "canny":
            kw.update(image=canny(crop_rgb), width=self.size, height=self.size,
                      controlnet_conditioning_scale=p.control, num_inference_steps=self.steps)
        else:
            # img2img only runs strength*steps of the schedule; scale up so `steps` actually run.
            kw.update(image=Image.fromarray(crop_rgb), strength=p.strength,
                      num_inference_steps=math.ceil(self.steps / p.strength))
        out = self.pipe(**kw).images[0]
        sync(self.device)
        return out

    def close(self) -> None:
        del self.pipe
        free(self.device)
