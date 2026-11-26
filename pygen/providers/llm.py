"""Text providers for the prompt enhancer."""

from __future__ import annotations

import base64
import io
import os
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..reliability import TransientError


@dataclass
class TextResult:
    text: str
    cost_usd: float = 0.0


class TemplateLLM:
    """Offline stand-in: applies the style rules a system prompt would ask for.

    prefix / suffix: fixed start and end of every prompt (style trigger words).
    fallback: used when the user typed nothing.
    """

    name = "template"

    def complete(self, system: str, user_text: str, images: list[np.ndarray], prefix: str = "", suffix: str = "", fallback: str = "an object") -> TextResult:
        text = re.sub(r"\s+", " ", user_text).strip().rstrip(".") or fallback
        return TextResult(f"{prefix}{text}{suffix}")


class OpenAILLM:
    """Chat model with vision: reads the system prompt, the user text and the images."""

    name = "openai"

    def __init__(self, model: str | None = None):
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError("install the SDK first: pip install openai") from exc
        self._openai = openai
        self._client = openai.OpenAI()
        self.model = model or os.environ.get("OPENAI_TEXT_MODEL", "gpt-4o-mini")
        # USD per 1M tokens; defaults are estimates, check current pricing for your model.
        self.price_in = float(os.environ.get("OPENAI_TEXT_PRICE_IN", "0.15"))
        self.price_out = float(os.environ.get("OPENAI_TEXT_PRICE_OUT", "0.60"))

    @staticmethod
    def _data_url(img: np.ndarray, max_side: int = 768) -> str:
        pil = Image.fromarray(img)
        pil.thumbnail((max_side, max_side))  # smaller image = fewer input tokens
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def complete(self, system: str, user_text: str, images: list[np.ndarray], **options) -> TextResult:
        content = [{"type": "text", "text": user_text or "No text request: write the prompt from the image."}]
        content += [{"type": "image_url", "image_url": {"url": self._data_url(img)}} for img in images]
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                **options,
            )
        except (
            self._openai.RateLimitError,
            self._openai.APITimeoutError,
            self._openai.APIConnectionError,
            self._openai.InternalServerError,
        ) as exc:
            raise TransientError(str(exc)) from exc

        usage = response.usage
        cost = (usage.prompt_tokens * self.price_in + usage.completion_tokens * self.price_out) / 1e6 if usage else 0.0
        return TextResult(response.choices[0].message.content or "", cost_usd=cost)


def get_llm(name: str):
    if name == "template":
        return TemplateLLM()
    if name == "openai":
        return OpenAILLM()
    raise ValueError(f"unknown text provider '{name}' (available: template, openai)")
