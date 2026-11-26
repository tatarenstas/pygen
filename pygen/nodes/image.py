"""Image I/O and geometry nodes. Images are RGB uint8 numpy arrays (H, W, 3)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import node


@node("load_image")
def load_image(ctx, path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


@node("save")
def save(ctx, image: np.ndarray, path: str) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out)
    return str(out)


def pick_closest_size(width: int, height: int, sizes: list[list[int]]) -> tuple[int, int]:
    """Choose the allowed size whose aspect ratio is closest to the input's.

    Ratios are compared in log space so 2:1 and 1:2 are equally far from 1:1.
    """
    if not sizes:
        raise ValueError("sizes must not be empty")
    target = np.log(width / height)
    best = min(sizes, key=lambda s: abs(np.log(s[0] / s[1]) - target))
    return int(best[0]), int(best[1])


@node("resize_to_allowed")
def resize_to_allowed(ctx, image: np.ndarray, sizes: list[list[int]]) -> np.ndarray:
    """Fit an image to one of the sizes a model accepts (scale to cover, center crop).

    Image models often accept only a few fixed resolutions. Cropping a little
    is usually better than padding, which the model would try to "fill in".
    """
    h, w = image.shape[:2]
    tw, th = pick_closest_size(w, h, sizes)
    scale = max(tw / w, th / h)
    nw, nh = max(tw, round(w * scale)), max(th, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw].copy()


@node("composite")
def composite(ctx, base: np.ndarray, overlay: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend overlay onto base using a 0..255 mask (soft edges supported).

    Used after inpainting to keep untouched pixels exactly as in the original,
    because generative models slightly change the whole image.
    """
    if base.shape != overlay.shape:
        overlay = cv2.resize(overlay, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    if mask.shape[:2] != base.shape[:2]:
        mask = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    blended = overlay.astype(np.float32) * alpha + base.astype(np.float32) * (1 - alpha)
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)
