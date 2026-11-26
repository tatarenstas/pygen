"""Graph boundary nodes: `input` (the user's form) and `output` (saved assets)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import node

TYPES = {"string", "number", "integer", "boolean", "image"}


def _coerce(name: str, spec: dict[str, Any], value: Any) -> Any:
    kind = spec.get("type", "string")
    if kind not in TYPES:
        raise ValueError(f"field '{name}': unknown type '{kind}'")
    if kind == "image":
        if isinstance(value, np.ndarray):
            return value
        return np.array(Image.open(value).convert("RGB"))
    if kind == "boolean":
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if kind in ("number", "integer"):
        number = int(value) if kind == "integer" else float(value)
        lo, hi = spec.get("min"), spec.get("max")
        if (lo is not None and number < lo) or (hi is not None and number > hi):
            raise ValueError(f"field '{name}': {number} is outside [{lo}, {hi}]")
        return number
    return str(value)


@node("input", outputs=lambda params: params.get("fields", {}).keys())
def input_node(ctx, fields: dict[str, dict[str, Any]], values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate the user's values against the form schema and expose each field as an output.

    fields: {"strength": {"type": "number", "default": 0.75, "min": 0.05, "max": 1}, ...}
    """
    values = values or {}
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"unknown input field(s): {', '.join(sorted(unknown))}")

    out = {}
    for name, spec in fields.items():
        if name in values and values[name] not in (None, ""):
            out[name] = _coerce(name, spec, values[name])
        elif "default" in spec:
            out[name] = _coerce(name, spec, spec["default"]) if spec["default"] is not None else None
        elif spec.get("required"):
            raise ValueError(f"required field '{name}' has no value")
        else:
            out[name] = None
    return out


def _flatten(items: list[Any]) -> list[np.ndarray]:
    flat = []
    for item in items:
        flat.extend(_flatten(item) if isinstance(item, (list, tuple)) else [item])
    return flat


@node("output", inputs=["outputs*", "reference?"], outputs=["paths"])
def output_node(
    ctx,
    outputs: list[Any] | None = None,
    reference: np.ndarray | None = None,
    directory: str = "out",
    prefix: str = "result",
    keep_same_size: bool = False,
) -> dict[str, Any]:
    """Collect every connected image (or list of images) and save them as PNG.

    keep_same_size: resize results back to the `reference` image's size, so the
    user gets an asset that drops into their document without re-scaling.
    """
    images = _flatten(outputs or [])
    if not images:
        raise ValueError("output node received no images")

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, img in enumerate(images, start=1):
        if keep_same_size and reference is not None and img.shape[:2] != reference.shape[:2]:
            img = cv2.resize(img, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_CUBIC)
        path = folder / f"{prefix}_{i}.png"
        Image.fromarray(img).save(path)
        paths.append(str(path))
    return {"paths": paths}
