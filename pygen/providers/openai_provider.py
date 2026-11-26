"""Prompt-guided inpainting through the OpenAI image edit API.

Needs `pip install openai` and OPENAI_API_KEY. Not used in tests.
"""

from __future__ import annotations

import base64
import io
import os

import numpy as np
from PIL import Image

from ..reliability import TransientError
from . import InpaintResult


def _png_bytes(img: Image.Image, name: str) -> io.BytesIO:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    buf.name = name  # the SDK uses the name to detect the file type
    return buf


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
        self.price_per_image = price_per_image if price_per_image is not None else float(
            os.environ.get("OPENAI_IMAGE_PRICE_USD", "0.04")
        )

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str = "", **options) -> InpaintResult:
        if not prompt:
            raise ValueError("the openai provider needs a prompt describing what to paint")
        h, w = image.shape[:2]

        # The API edits where the mask is transparent (alpha = 0).
        alpha = np.where(mask > 127, 0, 255).astype(np.uint8)
        mask_rgba = np.dstack([np.zeros((h, w, 3), np.uint8), alpha])

        errors = self._openai
        try:
            response = self._client.images.edit(
                model=self.model,
                image=_png_bytes(Image.fromarray(image), "image.png"),
                mask=_png_bytes(Image.fromarray(mask_rgba, "RGBA"), "mask.png"),
                prompt=prompt,
                size=f"{w}x{h}",
                **options,
            )
        except (errors.RateLimitError, errors.APITimeoutError, errors.APIConnectionError, errors.InternalServerError) as exc:
            raise TransientError(str(exc)) from exc

        data = base64.b64decode(response.data[0].b64_json)
        out = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        return InpaintResult(out, cost_usd=self.price_per_image)
