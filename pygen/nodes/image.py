"""Geometry and blending nodes. Images are RGB uint8 numpy arrays (H, W, 3)."""

from __future__ import annotations

import cv2
import numpy as np

from . import node


def pick_closest_size(width: int, height: int, sizes: list[list[int]]) -> tuple[int, int]:
    """Choose the allowed size whose aspect ratio is closest to the input's.

    Ratios are compared in log space so 2:1 and 1:2 are equally far from 1:1.
    """
    if not sizes:
        raise ValueError("sizes must not be empty")
    target = np.log(width / height)
    best = min(sizes, key=lambda s: abs(np.log(int(s[0]) / int(s[1])) - target))
    return int(best[0]), int(best[1])


@node("resize_to_allowed", inputs=["image"], outputs=["image"])
def resize_to_allowed(ctx, image: np.ndarray, sizes: list[list[int]], mode: str = "crop") -> dict:
    """Fit an image to one of the resolutions a model accepts.

    mode="crop": scale to cover the target and center-crop (loses a thin border).
    mode="pad":  scale to fit inside and extend the canvas outwards by repeating
                 edge pixels (keeps the whole picture; the model repaints the border).
    """
    h, w = image.shape[:2]
    tw, th = pick_closest_size(w, h, sizes)

    if mode == "crop":
        scale = max(tw / w, th / h)
        nw, nh = max(tw, round(w * scale)), max(th, round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        x0, y0 = (nw - tw) // 2, (nh - th) // 2
        return {"image": resized[y0 : y0 + th, x0 : x0 + tw].copy()}
    if mode == "pad":
        scale = min(tw / w, th / h)
        nw, nh = min(tw, round(w * scale)), min(th, round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        left, top = (tw - nw) // 2, (th - nh) // 2
        padded = cv2.copyMakeBorder(resized, top, th - nh - top, left, tw - nw - left, cv2.BORDER_REPLICATE)
        return {"image": padded}
    raise ValueError("mode must be 'crop' or 'pad'")


@node("composite", inputs=["base", "overlay", "mask"], outputs=["image"])
def composite(ctx, base: np.ndarray, overlay: np.ndarray, mask: np.ndarray) -> dict:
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
    return {"image": np.clip(blended + 0.5, 0, 255).astype(np.uint8)}
