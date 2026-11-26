"""Image-to-image model node."""

from __future__ import annotations

import numpy as np

from ..providers import get_image_provider
from . import node


@node("img2img", inputs=["image", "prompt?", "strength?", "num_images?", "seed?"], outputs=["images"])
def img2img(
    ctx,
    image: np.ndarray,
    prompt: str | None = None,
    strength: float | None = 0.75,
    num_images: int | None = 1,
    seed: int | None = None,
    provider: str = "opencv",
    **options,
) -> dict:
    """Generate `num_images` variations of the image guided by the prompt.

    strength: 0 keeps the original, 1 remakes it completely.
    """
    strength = 0.75 if strength is None else float(strength)
    num_images = 1 if num_images is None else int(num_images)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if not 1 <= num_images <= 4:
        raise ValueError("num_images must be between 1 and 4")

    result = get_image_provider(provider).img2img(
        image, prompt=prompt or "", strength=strength, num_images=num_images, seed=seed, **options
    )
    ctx.add_cost(result.cost_usd)
    return {"images": result.images}
