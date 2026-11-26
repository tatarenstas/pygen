"""Inpainting providers behind one small interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class InpaintResult:
    image: np.ndarray
    cost_usd: float = 0.0


class InpaintProvider(Protocol):
    name: str

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str = "", **options) -> InpaintResult: ...


def get_provider(name: str) -> InpaintProvider:
    # Imported lazily so the OpenAI SDK is only needed when actually used.
    if name == "opencv":
        from .opencv_provider import OpenCVProvider

        return OpenCVProvider()
    if name == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider()
    raise ValueError(f"unknown provider '{name}' (available: opencv, openai)")
