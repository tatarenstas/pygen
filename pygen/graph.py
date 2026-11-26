"""Graph model: nodes plus edges between named ports, validation and execution order.

JSON format (the shape a node-editor UI saves):

    {
      "nodes": [{"id": "model", "type": "img2img", "params": {...}, "retries": 3, "timeout": 120}],
      "edges": [{"source": "input", "sourceHandle": "image", "target": "model", "targetHandle": "image"}]
    }

`sourceHandle` is an output port of the source node, `targetHandle` an input
port of the target node. One output can feed many inputs; an input accepts
several edges only if its node type declares it as a multi-connection port.
Extra UI fields (position, labels, ...) are ignored.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


class GraphError(ValueError):
    """Raised when a graph is malformed (bad reference, wrong port, cycle)."""


@dataclass(frozen=True)
class NodeSpec:
    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    retries: int = 1  # total attempts for this node
    timeout: float | None = None  # seconds, None = no limit


@dataclass(frozen=True)
class Edge:
    source: str
    source_port: str
    target: str
    target_port: str

    def __str__(self) -> str:
        return f"{self.source}.{self.source_port} -> {self.target}.{self.target_port}"


@dataclass
class Graph:
    nodes: dict[str, NodeSpec]
    edges: list[Edge]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Graph":
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise GraphError("graph must have a non-empty 'nodes' list")

        nodes: dict[str, NodeSpec] = {}
        for raw in raw_nodes:
            node_id, node_type = raw.get("id"), raw.get("type")
            if not node_id or not node_type:
                raise GraphError(f"every node needs 'id' and 'type': {raw}")
            if node_id in nodes:
                raise GraphError(f"duplicate node id '{node_id}'")
            nodes[node_id] = NodeSpec(
                id=node_id,
                type=node_type,
                params=dict(raw.get("params", {})),
                retries=int(raw.get("retries", 1)),
                timeout=raw.get("timeout"),
            )

        edges = []
        for raw in data.get("edges", []):
            try:
                edges.append(Edge(raw["source"], raw["sourceHandle"], raw["target"], raw["targetHandle"]))
            except KeyError as exc:
                raise GraphError(f"edge is missing {exc}: {raw}") from None

        graph = cls(nodes, edges)
        graph.validate()
        return graph

    @classmethod
    def from_file(cls, path: str | Path) -> "Graph":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def incoming(self, node_id: str) -> dict[str, list[Edge]]:
        """Edges into a node, grouped by target port, in file order."""
        grouped: dict[str, list[Edge]] = defaultdict(list)
        for edge in self.edges:
            if edge.target == node_id:
                grouped[edge.target_port].append(edge)
        return grouped

    def validate(self, registry: Mapping[str, Any] | None = None) -> None:
        """Structural checks always; port checks when the node registry is given."""
        for spec in self.nodes.values():
            if spec.retries < 1:
                raise GraphError(f"node '{spec.id}': retries must be >= 1")
        for edge in self.edges:
            for end in (edge.source, edge.target):
                if end not in self.nodes:
                    raise GraphError(f"edge {edge}: node '{end}' does not exist")
        self.topological_order()  # raises on cycles

        if registry is None:
            return
        for spec in self.nodes.values():
            if spec.type not in registry:
                raise GraphError(f"node '{spec.id}': unknown type '{spec.type}'")
        for edge in self.edges:
            source_type = registry[self.nodes[edge.source].type]
            outputs = source_type.output_names(self.nodes[edge.source].params)
            if edge.source_port not in outputs:
                raise GraphError(f"edge {edge}: '{edge.source}' has no output '{edge.source_port}' (has: {', '.join(outputs)})")
            target_type = registry[self.nodes[edge.target].type]
            if edge.target_port not in target_type.inputs:
                raise GraphError(
                    f"edge {edge}: '{edge.target}' has no input '{edge.target_port}' (has: {', '.join(target_type.inputs)})"
                )
        for spec in self.nodes.values():
            node_type = registry[spec.type]
            connected = self.incoming(spec.id)
            for port in node_type.inputs.values():
                edges = connected.get(port.name, [])
                if len(edges) > 1 and not port.multiple:
                    raise GraphError(f"node '{spec.id}': input '{port.name}' accepts one connection, got {len(edges)}")
                if port.required and not edges and port.name not in spec.params:
                    raise GraphError(f"node '{spec.id}': required input '{port.name}' is not connected or set in params")

    def topological_order(self) -> list[str]:
        """Kahn's algorithm on node dependencies. Ties keep file order."""
        indegree = {node_id: 0 for node_id in self.nodes}
        children: dict[str, set[str]] = {node_id: set() for node_id in self.nodes}
        for edge in self.edges:
            if edge.target not in children[edge.source]:
                children[edge.source].add(edge.target)
                indegree[edge.target] += 1

        queue = deque(node_id for node_id, deg in indegree.items() if deg == 0)
        order = []
        while queue:
            node_id = queue.popleft()
            order.append(node_id)
            for child in sorted(children[node_id], key=list(self.nodes).index):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(order) != len(self.nodes):
            stuck = sorted(node_id for node_id, deg in indegree.items() if deg > 0)
            raise GraphError(f"graph has a cycle involving: {', '.join(stuck)}")
        return order
