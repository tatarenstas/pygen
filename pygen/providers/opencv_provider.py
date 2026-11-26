"""Offline inpainting with classical OpenCV algorithms (no key, no cost).

Good for removing small objects on simple backgrounds and for running the
pipeline in tests or CI. It does not use the prompt: it only propagates
surrounding pixels into the hole.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import InpaintResult

METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


class OpenCVProvider:
    name = "opencv"

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str = "", method: str = "telea", radius: int = 5) -> InpaintResult:
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}")
        binary = (mask > 127).astype(np.uint8) * 255
        out = cv2.inpaint(image, binary, radius, METHODS[method])
        return InpaintResult(out, cost_usd=0.0)
