"""Graph model: load a JSON graph, validate it and compute execution order."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class GraphError(ValueError):
    """Raised when a graph is malformed (unknown node, bad reference, cycle)."""


@dataclass(frozen=True)
class NodeSpec:
    id: str
    type: str
    inputs: dict[str, str] = field(default_factory=dict)  # input name -> source node id
    params: dict[str, Any] = field(default_factory=dict)
    retries: int = 1  # total attempts for this node
    timeout: float | None = None  # seconds, None = no limit


@dataclass
class Graph:
    nodes: dict[str, NodeSpec]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Graph":
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, dict) or not raw_nodes:
            raise GraphError("graph must have a non-empty 'nodes' object")

        nodes = {}
        for node_id, raw in raw_nodes.items():
            if "type" not in raw:
                raise GraphError(f"node '{node_id}' has no 'type'")
            nodes[node_id] = NodeSpec(
                id=node_id,
                type=raw["type"],
                inputs=dict(raw.get("inputs", {})),
                params=dict(raw.get("params", {})),
                retries=int(raw.get("retries", 1)),
                timeout=raw.get("timeout"),
            )
        graph = cls(nodes)
        graph.validate()
        return graph

    @classmethod
    def from_file(cls, path: str | Path) -> "Graph":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def validate(self, known_types: set[str] | None = None) -> None:
        for spec in self.nodes.values():
            if spec.retries < 1:
                raise GraphError(f"node '{spec.id}': retries must be >= 1")
            if known_types is not None and spec.type not in known_types:
                raise GraphError(f"node '{spec.id}': unknown type '{spec.type}'")
            for name, src in spec.inputs.items():
                if src not in self.nodes:
                    raise GraphError(f"node '{spec.id}': input '{name}' refers to missing node '{src}'")
        self.topological_order()  # raises on cycles

    def topological_order(self) -> list[str]:
        """Kahn's algorithm. Ties keep the order nodes appear in the file."""
        indegree = {node_id: 0 for node_id in self.nodes}
        children: dict[str, list[str]] = {node_id: [] for node_id in self.nodes}
        for spec in self.nodes.values():
            for src in set(spec.inputs.values()):
                indegree[spec.id] += 1
                children[src].append(spec.id)

        queue = deque(node_id for node_id, deg in indegree.items() if deg == 0)
        order = []
        while queue:
            node_id = queue.popleft()
            order.append(node_id)
            for child in children[node_id]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(order) != len(self.nodes):
            stuck = sorted(node_id for node_id, deg in indegree.items() if deg > 0)
            raise GraphError(f"graph has a cycle involving: {', '.join(stuck)}")
        return order
