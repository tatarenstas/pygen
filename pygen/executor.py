"""Run a validated graph node by node, passing values along edges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph import Graph, GraphError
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


def run(
    graph: Graph,
    log: RunLog | None = None,
    values: dict[str, Any] | None = None,
    retry_base_delay: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Execute every node in dependency order; return outputs as {node_id: {port: value}}.

    `values` are the run's user inputs (what a person types into the form);
    they are merged into every `input` node.

    Stops at the first failed node: downstream nodes cannot run without the
    missing value, and further model calls would be wasted money.
    """
    graph.validate(registry=REGISTRY)
    log = log or RunLog()
    results: dict[str, dict[str, Any]] = {}

    for node_id in graph.topological_order():
        spec = graph.nodes[node_id]
        node_type = REGISTRY[spec.type]

        params = dict(spec.params)
        if spec.type == "input" and values:
            params["values"] = {**params.get("values", {}), **values}

        # Connected ports win over params of the same name; params fill the rest.
        kwargs = dict(params)
        for port_name, edges in graph.incoming(node_id).items():
            received = [results[e.source][e.source_port] for e in edges]
            kwargs[port_name] = received if node_type.inputs[port_name].multiple else received[0]

        try:
            with log.step(node_id, spec.type) as record:
                ctx = NodeContext(node_id, record)

                def attempt():
                    return call_with_timeout(lambda: node_type.fn(ctx, **kwargs), spec.timeout)

                def count_retry(_attempt, _exc):
                    record.retries += 1

                out = with_retry(attempt, attempts=spec.retries, base_delay=retry_base_delay, on_retry=count_retry)
                missing = set(node_type.output_names(params)) - set(out)
                if missing:
                    raise GraphError(f"node returned no value for output(s): {', '.join(sorted(missing))}")
                results[node_id] = out
        except Exception as exc:
            raise NodeFailed(node_id, exc) from exc

    return results
