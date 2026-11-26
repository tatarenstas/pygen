import numpy as np
import pytest
from PIL import Image

from pygen import Graph, NodeFailed, RunLog, run
from pygen.nodes import REGISTRY, node
from pygen.reliability import TransientError


@pytest.fixture
def temp_node():
    """Register throwaway node types for a test and remove them afterwards."""
    added = []

    def register(name, fn):
        node(name)(fn)
        added.append(name)

    yield register
    for name in added:
        REGISTRY.pop(name, None)


def test_end_to_end_removes_object(tmp_path):
    img = np.full((200, 300, 3), (180, 180, 190), np.uint8)
    img[80:120, 130:170] = (220, 30, 30)
    Image.fromarray(img).save(tmp_path / "in.png")

    graph = Graph.from_dict({"nodes": {
        "src": {"type": "load_image", "params": {"path": str(tmp_path / "in.png")}},
        "mask": {"type": "make_mask", "inputs": {"image": "src"}, "params": {"shape": "color", "color": [220, 30, 30], "tolerance": 30, "grow": 3}},
        "paint": {"type": "inpaint", "inputs": {"image": "src", "mask": "mask"}, "params": {"provider": "opencv"}},
        "blend": {"type": "composite", "inputs": {"base": "src", "overlay": "paint", "mask": "mask"}},
        "out": {"type": "save", "inputs": {"image": "blend"}, "params": {"path": str(tmp_path / "out.png")}},
    }})
    log = RunLog()
    results = run(graph, log)

    out = np.array(Image.open(results["out"]))
    red = (out[..., 0] > 200) & (out[..., 1] < 60)
    assert red.sum() == 0  # the red square is gone
    assert np.array_equal(out[:50, :50], img[:50, :50])  # background untouched
    assert [s.status for s in log.steps] == ["ok"] * 5


def test_transient_failures_are_retried_and_logged(temp_node):
    calls = {"n": 0}

    def flaky(ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("rate limited")
        ctx.add_cost(0.02)
        return "done"

    temp_node("flaky", flaky)
    log = RunLog()
    graph = Graph.from_dict({"nodes": {"a": {"type": "flaky", "retries": 3}}})
    assert run(graph, log, retry_base_delay=0.0)["a"] == "done"
    assert log.steps[0].retries == 2
    assert log.steps[0].cost_usd == pytest.approx(0.02)


def test_failure_stops_downstream_nodes(temp_node):
    ran = []
    temp_node("broken", lambda ctx: (_ for _ in ()).throw(ValueError("bad input")))
    temp_node("after", lambda ctx, x: ran.append(x))

    graph = Graph.from_dict({"nodes": {
        "a": {"type": "broken", "retries": 3},
        "b": {"type": "after", "inputs": {"x": "a"}},
    }})
    log = RunLog()
    with pytest.raises(NodeFailed, match="node 'a' failed"):
        run(graph, log, retry_base_delay=0.0)
    assert ran == []
    assert log.steps[0].status == "failed" and log.steps[0].retries == 0  # bugs are not retried


def test_unknown_node_type_fails_before_running():
    graph = Graph.from_dict({"nodes": {"a": {"type": "no_such_node"}}})
    with pytest.raises(Exception, match="unknown type"):
        run(graph)
