"""CLI: python -m pygen run graphs/img2img_demo.json --set prompt="a red fox" --set strength=0.5"""

from __future__ import annotations

import argparse
import sys

from .executor import NodeFailed, run
from .graph import Graph, GraphError
from .runlog import RunLog


def parse_values(pairs: list[str]) -> dict[str, str]:
    values = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got '{pair}'")
        values[key.strip()] = value
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pygen")
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="execute a graph JSON file")
    run_cmd.add_argument("graph")
    run_cmd.add_argument("--set", dest="values", action="append", default=[], metavar="KEY=VALUE",
                         help="value for a field of the graph's input node (repeatable)")
    run_cmd.add_argument("--log-dir", default="runs")
    args = parser.parse_args(argv)

    try:
        graph = Graph.from_file(args.graph)
    except GraphError as exc:
        print(f"invalid graph: {exc}", file=sys.stderr)
        return 2

    log = RunLog()
    code = 0
    try:
        results = run(graph, log, values=parse_values(args.values))
        for node_id, outputs in results.items():
            if "paths" in outputs:
                print(f"{node_id}: " + ", ".join(outputs["paths"]))
    except (NodeFailed, GraphError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    print(log.summary())
    print(f"log: {log.save(args.log_dir)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
