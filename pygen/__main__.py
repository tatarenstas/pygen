"""CLI: python -m pygen run graphs/inpaint_demo.json"""

from __future__ import annotations

import argparse
import sys

from .executor import NodeFailed, run
from .graph import Graph, GraphError
from .runlog import RunLog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pygen")
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="execute a graph JSON file")
    run_cmd.add_argument("graph")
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
        run(graph, log)
    except (NodeFailed, GraphError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    print(log.summary())
    print(f"log: {log.save(args.log_dir)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
