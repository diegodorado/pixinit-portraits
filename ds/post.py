"""From the teacher's image to the target sprite. (Grid snap comes later.)"""

import cv2
import numpy as np
from PIL import Image


def quantize(pil_img: Image.Image, px: int, colors: int,
             mask: Image.Image | None = None, bg: tuple[int, int, int] | None = None) -> Image.Image:
    """Nearest-neighbour down to px x px, then k-means to `colors` colors.

    With a person mask and a bg color, pixels well outside the person (a few pixels of slack,
    since pixel art doesn't trace the photo's outline) become exactly bg, and the person gets
    the other colors - 1."""
    small = np.array(pil_img.convert("RGB").resize((px, px), Image.Resampling.NEAREST))
    out_bg = None
    if mask is not None and bg is not None:
        m = np.array(mask.convert("L").resize((px, px), Image.Resampling.BILINEAR)) > 64
        m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        out_bg = ~m
        colors -= 1
    pixels = (small[~out_bg] if out_bg is not None else small.reshape(-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    # Fixed RNG seed: k-means++ init is random, and the same input should give the same sprite.
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(pixels, colors, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    fg = np.clip(centers[labels.flatten()], 0, 255).astype(np.uint8)
    if out_bg is None:
        return Image.fromarray(fg.reshape(px, px, 3))
    out = np.empty_like(small)
    out[~out_bg] = fg
    out[out_bg] = bg
    return Image.fromarray(out)
