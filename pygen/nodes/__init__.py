"""Node registry.

A node type is a function `fn(ctx, **inputs, **params) -> dict[output_port, value]`
registered with its ports:

    @node("composite", inputs=["base", "overlay", "mask"], outputs=["image"])

Input port suffixes: "name?" = optional, "name*" = optional and accepts many
connections (the function then gets a list).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

Outputs = Iterable[str] | Callable[[dict[str, Any]], Iterable[str]]


@dataclass(frozen=True)
class Port:
    name: str
    required: bool = True
    multiple: bool = False

    @classmethod
    def parse(cls, spec: str) -> "Port":
        if spec.endswith("*"):
            return cls(spec[:-1], required=False, multiple=True)
        if spec.endswith("?"):
            return cls(spec[:-1], required=False)
        return cls(spec)


@dataclass(frozen=True)
class NodeType:
    name: str
    fn: Callable[..., dict[str, Any]]
    inputs: dict[str, Port]
    outputs: Outputs

    def output_names(self, params: dict[str, Any]) -> list[str]:
        """Static list, or computed from params (e.g. an input form's fields)."""
        names = self.outputs(params) if callable(self.outputs) else self.outputs
        return list(names)


REGISTRY: dict[str, NodeType] = {}


def node(name: str, inputs: Iterable[str] = (), outputs: Outputs = ()):
    """Register a function as a node type usable from graph JSON."""

    def decorator(fn):
        if name in REGISTRY:
            raise ValueError(f"node type '{name}' registered twice")
        ports = {p.name: p for p in map(Port.parse, inputs)}
        REGISTRY[name] = NodeType(name, fn, ports, outputs if callable(outputs) else tuple(outputs))
        return fn

    return decorator


# Importing the modules registers their nodes.
from . import image, inpaint, io, mask, model, prompt  # noqa: E402,F401
