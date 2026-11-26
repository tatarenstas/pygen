"""Prompt enhancer: turn a short (or empty) user request into a model-ready prompt."""

from __future__ import annotations

import numpy as np

from ..providers.llm import get_llm
from . import node


@node("enhance_prompt", inputs=["prompt?", "reference_images*"], outputs=["prompt"])
def enhance_prompt(
    ctx,
    prompt: str | None = None,
    reference_images: list[np.ndarray] | None = None,
    system_prompt: str = "Rewrite the request as one concise, visual English prompt for an image model.\n\nRequest: {{prompt}}",
    provider: str = "template",
    **options,
) -> dict:
    """Fill `{{prompt}}` in the system prompt and ask an LLM for the final prompt.

    With no user text the LLM describes the reference image instead, so a user
    can upload a picture and press "generate" without typing anything.
    provider="template" is an offline stand-in for tests and demos.
    """
    user_text = (prompt or "").strip()
    images = [img for img in (reference_images or []) if img is not None]
    if not user_text and not images and provider != "template":
        raise ValueError("enhance_prompt needs a prompt or a reference image")

    result = get_llm(provider).complete(system_prompt.replace("{{prompt}}", user_text), user_text, images, **options)
    ctx.add_cost(result.cost_usd)
    return {"prompt": result.text.strip()}
