"""Node registry. A node is a plain function `fn(ctx, **inputs, **params)`."""

from __future__ import annotations

from typing import Any, Callable

REGISTRY: dict[str, Callable[..., Any]] = {}


def node(name: str):
    """Register a function as a node type usable from graph JSON."""

    def decorator(fn):
        if name in REGISTRY:
            raise ValueError(f"node type '{name}' registered twice")
        REGISTRY[name] = fn
        return fn

    return decorator


# Importing the modules registers their nodes.
from . import image, inpaint, mask  # noqa: E402,F401
