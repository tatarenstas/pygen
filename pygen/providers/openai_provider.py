"""Prompt-guided editing through the OpenAI image edit API.

Needs `pip install openai` and OPENAI_API_KEY. Not used in tests.
"""

from __future__ import annotations

import base64
import io
import os

import numpy as np
from PIL import Image

from ..reliability import TransientError
from . import ImageResult


def png_file(img: Image.Image, name: str) -> io.BytesIO:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    buf.name = name  # the SDK uses the name to detect the file type
    return buf


def transient_errors(openai_module) -> tuple[type[Exception], ...]:
    """Errors worth retrying: rate limits, timeouts, network and 5xx."""
    return (
        openai_module.RateLimitError,
        openai_module.APITimeoutError,
        openai_module.APIConnectionError,
        openai_module.InternalServerError,
    )


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str | None = None, price_per_image: float | None = None):
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError("install the SDK first: pip install openai") from exc
        self._openai = openai
        self._client = openai.OpenAI()
        self.model = model or os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-1")
        # Estimated price per generated image; check current pricing for your model and quality.
        self.price_per_image = (
            price_per_image if price_per_image is not None else float(os.environ.get("OPENAI_IMAGE_PRICE_USD", "0.04"))
        )

    def _edit(self, image: np.ndarray, prompt: str, mask_rgba: np.ndarray | None = None, n: int = 1, **options) -> ImageResult:
        if not prompt:
            raise ValueError("the openai provider needs a prompt")
        h, w = image.shape[:2]
        kwargs = dict(model=self.model, image=png_file(Image.fromarray(image), "image.png"), prompt=prompt, n=n, size=f"{w}x{h}")
        if mask_rgba is not None:
            kwargs["mask"] = png_file(Image.fromarray(mask_rgba, "RGBA"), "mask.png")
        try:
            response = self._client.images.edit(**kwargs, **options)
        except transient_errors(self._openai) as exc:
            raise TransientError(str(exc)) from exc

        images = [np.array(Image.open(io.BytesIO(base64.b64decode(d.b64_json))).convert("RGB")) for d in response.data]
        return ImageResult(images, cost_usd=self.price_per_image * len(images))

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str = "", **options) -> ImageResult:
        # The API edits where the mask is transparent (alpha = 0).
        h, w = mask.shape[:2]
        alpha = np.where(mask > 127, 0, 255).astype(np.uint8)
        return self._edit(image, prompt, np.dstack([np.zeros((h, w, 3), np.uint8), alpha]), **options)

    def img2img(
        self, image: np.ndarray, prompt: str = "", strength: float = 0.75, num_images: int = 1, seed: int | None = None, **options
    ) -> ImageResult:
        # The edit API has no strength or seed parameter; they are accepted for a
        # common interface and ignored here. Diffusion APIs (e.g. Flux img2img) use both.
        return self._edit(image, prompt, n=num_images, **options)
