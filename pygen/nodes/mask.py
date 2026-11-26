"""Mask nodes. Masks are uint8 (H, W): 255 = area to change, 0 = keep."""

from __future__ import annotations

import cv2
import numpy as np

from . import node


@node("make_mask", inputs=["image"], outputs=["mask"])
def make_mask(
    ctx,
    image: np.ndarray,
    shape: str = "rect",
    box: list[int] | None = None,
    color: list[int] | None = None,
    tolerance: float = 40.0,
    grow: int = 0,
    feather: int = 0,
) -> dict:
    """Build an edit mask.

    shape="rect" / "ellipse": fill `box` = [x0, y0, x1, y1].
    shape="color": select pixels within `tolerance` (RGB distance) of `color`,
                   keeping only the largest connected region to drop noise.
    grow:    dilate by N px so the model also repaints the object's edge/shadow.
    feather: blur the edge by N px for a soft blend in `composite`.
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)

    if shape in ("rect", "ellipse"):
        if not box or len(box) != 4:
            raise ValueError("box=[x0, y0, x1, y1] is required for rect/ellipse")
        x0, y0, x1, y1 = (int(v) for v in box)
        if shape == "rect":
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)
        else:
            center = ((x0 + x1) // 2, (y0 + y1) // 2)
            axes = (abs(x1 - x0) // 2, abs(y1 - y0) // 2)
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, thickness=-1)
    elif shape == "color":
        if color is None:
            raise ValueError("color=[r, g, b] is required for shape='color'")
        dist = np.linalg.norm(image.astype(np.float32) - np.array(color, np.float32), axis=2)
        mask[dist <= tolerance] = 255
        mask = _fill_holes(_largest_component(mask))
    else:
        raise ValueError(f"unknown shape '{shape}'")

    if grow > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, kernel)
    if feather > 0:
        k = 2 * feather + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return {"mask": mask}


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Highlights or reflections inside an object should be repainted too."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    return filled


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)
