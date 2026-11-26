"""Inpainting node: repaint the masked area with the chosen provider."""

from __future__ import annotations

import numpy as np

from ..providers import get_provider
from . import node


@node("inpaint")
def inpaint(ctx, image: np.ndarray, mask: np.ndarray, provider: str = "opencv", prompt: str = "", **options) -> np.ndarray:
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(f"mask {mask.shape[:2]} does not match image {image.shape[:2]}")
    if not mask.any():
        return image.copy()  # nothing to repaint, skip the (possibly paid) call

    result = get_provider(provider).inpaint(image, mask, prompt=prompt, **options)
    ctx.add_cost(result.cost_usd)
    return result.image
