"""Run a validated graph node by node."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph import Graph
from .nodes import REGISTRY
from .reliability import call_with_timeout, with_retry
from .runlog import RunLog, StepRecord


@dataclass
class NodeContext:
    """What a node may touch besides its inputs: its id and the cost meter."""

    node_id: str
    record: StepRecord

    def add_cost(self, usd: float) -> None:
        self.record.cost_usd += usd


class NodeFailed(RuntimeError):
    def __init__(self, node_id: str, cause: Exception):
        super().__init__(f"node '{node_id}' failed: {type(cause).__name__}: {cause}")
        self.node_id = node_id
        self.cause = cause


def run(graph: Graph, log: RunLog | None = None, retry_base_delay: float = 1.0) -> dict[str, Any]:
    """Execute every node in dependency order and return outputs by node id.

    Stops at the first failed node: its downstream nodes cannot run without
    the missing input, and spending more model calls would be wasted money.
    """
    graph.validate(known_types=set(REGISTRY))
    log = log or RunLog()
    results: dict[str, Any] = {}

    for node_id in graph.topological_order():
        spec = graph.nodes[node_id]
        fn = REGISTRY[spec.type]
        inputs = {name: results[src] for name, src in spec.inputs.items()}

        try:
            with log.step(node_id, spec.type) as record:
                ctx = NodeContext(node_id, record)

                def attempt():
                    return call_with_timeout(lambda: fn(ctx, **inputs, **spec.params), spec.timeout)

                def count_retry(_attempt, _exc):
                    record.retries += 1

                results[node_id] = with_retry(
                    attempt, attempts=spec.retries, base_delay=retry_base_delay, on_retry=count_retry
                )
        except Exception as exc:
            raise NodeFailed(node_id, exc) from exc

    return results
