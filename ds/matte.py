"""Background removal: a soft mask of the person in a crop, so the teacher draws on a flat color.

BiRefNet (MIT, github.com/ZhengPeng7/BiRefNet), loaded from the Hub with its own model code,
pinned to a reviewed revision. Good on hair edges, which matter at 128 px. It runs once per
photo, in the crop stage; the mask is cached next to the crop.
"""

import numpy as np
import torch
from PIL import Image

REPO = "ZhengPeng7/BiRefNet"
REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"  # reviewed 2026-12-18: model code only, no I/O
SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Matte:
    def __init__(self, device: str | None = None):
        from transformers import AutoModelForImageSegmentation

        from .teacher import pick_device

        self.device = device or pick_device()
        self.model = AutoModelForImageSegmentation.from_pretrained(
            REPO, revision=REVISION, trust_remote_code=True).to(self.device).eval()
        self.dtype = next(self.model.parameters()).dtype  # the checkpoint loads in fp16

    @torch.no_grad()
    def mask(self, rgb: np.ndarray) -> np.ndarray:
        """uint8 mask, 255 = person, same size as the image."""
        h, w = rgb.shape[:2]
        x = np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32) / 255
        x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None]).to(self.device, self.dtype)
        pred = self.model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
        m = Image.fromarray((pred * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        return keep_center(np.asarray(m))


def keep_center(mask: np.ndarray) -> np.ndarray:
    """Only the part connected to the person in the middle of the crop: drops a second person
    or an object in front that BiRefNet also kept (the crop is centered on the face)."""
    import cv2

    n, lab = cv2.connectedComponents((mask > 127).astype(np.uint8))
    if n <= 2:
        return mask
    h, w = mask.shape
    cy, cx = h // 2, w // 2
    centre = lab[cy - h // 8 : cy + h // 8, cx - w // 8 : cx + w // 8]
    ids, counts = np.unique(centre[centre > 0], return_counts=True)
    if not len(ids):
        return mask
    keep = (lab == ids[counts.argmax()]).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8))  # keep the soft edge around it
    return (mask * keep).astype(np.uint8)


def flatten(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """The person over a flat color, blended by the soft mask (keeps hair edges soft)."""
    a = (mask.astype(np.float32) / 255)[..., None]
    return (rgb * a + np.array(color, np.float32) * (1 - a)).round().astype(np.uint8)


def hex_rgb(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))
