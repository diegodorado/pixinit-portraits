"""From the teacher's image to the target sprite. (Grid snap comes later.)"""

import cv2
import numpy as np
from PIL import Image


def quantize(pil_img: Image.Image, px: int, colors: int) -> Image.Image:
    """Nearest-neighbour down to px x px, then k-means to `colors` colors."""
    small = np.array(pil_img.convert("RGB").resize((px, px), Image.Resampling.NEAREST))
    pixels = small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    # Fixed RNG seed: k-means++ init is random, and the same input should give the same sprite.
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(pixels, colors, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    out = np.clip(centers[labels.flatten()], 0, 255).astype(np.uint8).reshape(px, px, 3)
    return Image.fromarray(out)
