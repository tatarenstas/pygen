"""Offline provider built on classical OpenCV algorithms (no key, no cost).

It lets the whole pipeline run in tests, CI and demos. It ignores the prompt:
inpainting only propagates surrounding pixels into the hole, and img2img is
an edge-preserving stylization blended with the original by `strength`.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import ImageResult

METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


class OpenCVProvider:
    name = "opencv"

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str = "", method: str = "telea", radius: int = 5) -> ImageResult:
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}")
        binary = (mask > 127).astype(np.uint8) * 255
        return ImageResult([cv2.inpaint(image, binary, radius, METHODS[method])])

    def img2img(
        self, image: np.ndarray, prompt: str = "", strength: float = 0.75, num_images: int = 1, seed: int | None = None
    ) -> ImageResult:
        rng = np.random.default_rng(seed)
        images = []
        for _ in range(num_images):
            # Each variation gets its own filter settings, like a new seed would.
            styled = cv2.stylization(image, sigma_s=float(rng.uniform(30, 90)), sigma_r=float(rng.uniform(0.3, 0.6)))
            blended = image.astype(np.float32) * (1 - strength) + styled.astype(np.float32) * strength
            images.append(np.clip(blended + 0.5, 0, 255).astype(np.uint8))
        return ImageResult(images)
