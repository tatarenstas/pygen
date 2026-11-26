import pytest

from pygen.graph import Graph, GraphError


def make(nodes):
    return Graph.from_dict({"nodes": nodes})


def test_topological_order_respects_dependencies():
    g = make({
        "c": {"type": "x", "inputs": {"a": "a", "b": "b"}},
        "a": {"type": "x"},
        "b": {"type": "x", "inputs": {"a": "a"}},
    })
    order = g.topological_order()
    assert order.index("a") < order.index("b") < order.index("c")


def test_cycle_is_rejected():
    with pytest.raises(GraphError, match="cycle"):
        make({
            "a": {"type": "x", "inputs": {"in": "b"}},
            "b": {"type": "x", "inputs": {"in": "a"}},
        })


def test_missing_input_reference_is_rejected():
    with pytest.raises(GraphError, match="missing node 'ghost'"):
        make({"a": {"type": "x", "inputs": {"in": "ghost"}}})


def test_unknown_type_is_rejected_when_types_are_known():
    g = make({"a": {"type": "nope"}})
    with pytest.raises(GraphError, match="unknown type"):
        g.validate(known_types={"load_image"})


def test_node_without_type_is_rejected():
    with pytest.raises(GraphError, match="no 'type'"):
        make({"a": {}})
