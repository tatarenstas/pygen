"""Image model providers behind one small interface.

Every provider implements `inpaint(...)` and `img2img(...)` and reports its
cost, so nodes stay the same when the model behind them changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class ImageResult:
    images: list[np.ndarray] = field(default_factory=list)
    cost_usd: float = 0.0


class ImageProvider(Protocol):
    name: str

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str = "", **options) -> ImageResult: ...

    def img2img(
        self, image: np.ndarray, prompt: str = "", strength: float = 0.75, num_images: int = 1, seed: int | None = None, **options
    ) -> ImageResult: ...


def get_image_provider(name: str) -> ImageProvider:
    # Imported lazily so the OpenAI SDK is only needed when actually used.
    if name == "opencv":
        from .opencv_provider import OpenCVProvider

        return OpenCVProvider()
    if name == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider()
    raise ValueError(f"unknown image provider '{name}' (available: opencv, openai)")
