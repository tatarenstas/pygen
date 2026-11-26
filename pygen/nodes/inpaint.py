"""Inpainting node: repaint the masked area with the chosen provider."""

from __future__ import annotations

import numpy as np

from ..providers import get_image_provider
from . import node


@node("inpaint", inputs=["image", "mask", "prompt?"], outputs=["image"])
def inpaint(ctx, image: np.ndarray, mask: np.ndarray, prompt: str | None = None, provider: str = "opencv", **options) -> dict:
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(f"mask {mask.shape[:2]} does not match image {image.shape[:2]}")
    if not mask.any():
        return {"image": image.copy()}  # nothing to repaint, skip the (possibly paid) call

    result = get_image_provider(provider).inpaint(image, mask, prompt=prompt or "", **options)
    ctx.add_cost(result.cost_usd)
    return {"image": result.images[0]}
