import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pygen import Graph, NodeFailed, RunLog, run
from pygen.nodes import REGISTRY, node
from pygen.reliability import TransientError

ROOT = Path(__file__).resolve().parents[1]


def edge(src, sport, dst, dport):
    return {"source": src, "sourceHandle": sport, "target": dst, "targetHandle": dport}


@pytest.fixture
def temp_node():
    """Register throwaway node types for a test and remove them afterwards."""
    added = []

    def register(name, fn, inputs=(), outputs=("out",)):
        node(name, inputs=inputs, outputs=outputs)(fn)
        added.append(name)

    yield register
    for name in added:
        REGISTRY.pop(name, None)


def test_inpaint_pipeline_removes_object(tmp_path):
    img = np.full((200, 300, 3), (180, 180, 190), np.uint8)
    img[80:120, 130:170] = (220, 30, 30)
    Image.fromarray(img).save(tmp_path / "in.png")

    graph = Graph.from_dict({
        "nodes": [
            {"id": "in", "type": "input", "params": {"fields": {"image": {"type": "image", "required": True}}}},
            {"id": "mask", "type": "make_mask", "params": {"shape": "color", "color": [220, 30, 30], "tolerance": 30, "grow": 3}},
            {"id": "paint", "type": "inpaint", "params": {"provider": "opencv"}},
            {"id": "blend", "type": "composite"},
            {"id": "out", "type": "output", "params": {"directory": str(tmp_path / "out")}},
        ],
        "edges": [
            edge("in", "image", "mask", "image"),
            edge("in", "image", "paint", "image"),
            edge("mask", "mask", "paint", "mask"),
            edge("in", "image", "blend", "base"),
            edge("paint", "image", "blend", "overlay"),
            edge("mask", "mask", "blend", "mask"),
            edge("blend", "image", "out", "outputs"),
        ],
    })
    log = RunLog()
    results = run(graph, log, values={"image": str(tmp_path / "in.png")})

    out = np.array(Image.open(results["out"]["paths"][0]))
    assert ((out[..., 0] > 200) & (out[..., 1] < 60)).sum() == 0  # red square is gone
    assert np.array_equal(out[:50, :50], img[:50, :50])  # background untouched
    assert [s.status for s in log.steps] == ["ok"] * 5


def test_multiple_connections_arrive_as_list_in_edge_order(temp_node):
    got = {}

    def collect(ctx, items):
        got["items"] = items
        return {"out": None}

    temp_node("const", lambda ctx, value: {"out": value})
    temp_node("collect", collect, inputs=["items*"])
    graph = Graph.from_dict({
        "nodes": [
            {"id": "a", "type": "const", "params": {"value": 1}},
            {"id": "b", "type": "const", "params": {"value": 2}},
            {"id": "c", "type": "collect"},
        ],
        "edges": [edge("b", "out", "c", "items"), edge("a", "out", "c", "items")],
    })
    run(graph)
    assert got["items"] == [2, 1]


def test_connected_port_overrides_param(temp_node):
    temp_node("const", lambda ctx, value: {"out": value})
    temp_node("echo", lambda ctx, x: {"out": x}, inputs=["x"])
    graph = Graph.from_dict({
        "nodes": [
            {"id": "a", "type": "const", "params": {"value": "from edge"}},
            {"id": "b", "type": "echo", "params": {"x": "from params"}},
        ],
        "edges": [edge("a", "out", "b", "x")],
    })
    assert run(graph)["b"]["out"] == "from edge"


def test_transient_failures_are_retried_and_logged(temp_node):
    calls = {"n": 0}

    def flaky(ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("rate limited")
        ctx.add_cost(0.02)
        return {"out": "done"}

    temp_node("flaky", flaky)
    log = RunLog()
    graph = Graph.from_dict({"nodes": [{"id": "a", "type": "flaky", "retries": 3}]})
    assert run(graph, log, retry_base_delay=0.0)["a"]["out"] == "done"
    assert log.steps[0].retries == 2
    assert log.steps[0].cost_usd == pytest.approx(0.02)


def test_failure_stops_downstream_nodes(temp_node):
    ran = []

    def broken(ctx):
        raise ValueError("bad input")

    temp_node("broken", broken)
    temp_node("after", lambda ctx, x: ran.append(x), inputs=["x"])
    graph = Graph.from_dict({
        "nodes": [{"id": "a", "type": "broken", "retries": 3}, {"id": "b", "type": "after"}],
        "edges": [edge("a", "out", "b", "x")],
    })
    log = RunLog()
    with pytest.raises(NodeFailed, match="node 'a' failed"):
        run(graph, log, retry_base_delay=0.0)
    assert ran == []
    assert log.steps[0].status == "failed" and log.steps[0].retries == 0  # bugs are not retried


def test_missing_output_is_reported(temp_node):
    temp_node("lazy", lambda ctx: {}, outputs=("image",))
    with pytest.raises(NodeFailed, match="no value for output"):
        run(Graph.from_dict({"nodes": [{"id": "a", "type": "lazy"}]}))


@pytest.mark.parametrize("name", ["img2img_demo.json", "inpaint_demo.json", "img2img_openai.json"])
def test_shipped_graphs_are_valid(name):
    Graph.from_dict(json.loads((ROOT / "graphs" / name).read_text())).validate(REGISTRY)


def test_img2img_demo_runs_offline(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    data = json.loads((ROOT / "graphs" / "img2img_demo.json").read_text())
    for n in data["nodes"]:
        if n["type"] == "output":
            n["params"]["directory"] = str(tmp_path)
    results = run(Graph.from_dict(data), values={"prompt": "a brick wall with a red ball", "num_images": "2"})
    paths = results["out"]["paths"]
    assert len(paths) == 2
    assert Image.open(paths[0]).size == Image.open(ROOT / "examples" / "input.png").size  # keep_same_size
    assert results["enhance"]["prompt"] == "watercolor illustration of a brick wall with a red ball, soft paper texture"
