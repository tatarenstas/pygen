import pytest

from pygen.graph import Graph, GraphError
from pygen.nodes import REGISTRY


def edge(src, sport, dst, dport):
    return {"source": src, "sourceHandle": sport, "target": dst, "targetHandle": dport}


def make(nodes, edges=()):
    return Graph.from_dict({"nodes": nodes, "edges": list(edges)})


def test_topological_order_follows_edges():
    g = make(
        [{"id": "c", "type": "x"}, {"id": "a", "type": "x"}, {"id": "b", "type": "x"}],
        [edge("a", "o", "b", "i"), edge("b", "o", "c", "i"), edge("a", "o", "c", "j")],
    )
    order = g.topological_order()
    assert order.index("a") < order.index("b") < order.index("c")


def test_cycle_is_rejected():
    with pytest.raises(GraphError, match="cycle"):
        make([{"id": "a", "type": "x"}, {"id": "b", "type": "x"}], [edge("a", "o", "b", "i"), edge("b", "o", "a", "i")])


def test_edge_to_missing_node_is_rejected():
    with pytest.raises(GraphError, match="'ghost' does not exist"):
        make([{"id": "a", "type": "x"}], [edge("a", "o", "ghost", "i")])


def test_duplicate_ids_are_rejected():
    with pytest.raises(GraphError, match="duplicate"):
        make([{"id": "a", "type": "x"}, {"id": "a", "type": "y"}])


def test_ui_fields_are_ignored():
    g = make([{"id": "a", "type": "x", "position": {"x": 1, "y": 2}, "data": {"label": "A"}}])
    assert g.nodes["a"].params == {}


def test_unknown_type_is_rejected_with_registry():
    with pytest.raises(GraphError, match="unknown type"):
        make([{"id": "a", "type": "nope"}]).validate(REGISTRY)


def test_wrong_output_port_is_rejected():
    g = make(
        [{"id": "m", "type": "make_mask", "params": {"image": None}}, {"id": "o", "type": "output"}],
        [edge("m", "image", "o", "outputs")],
    )
    with pytest.raises(GraphError, match="has no output 'image'"):
        g.validate(REGISTRY)


def test_wrong_input_port_is_rejected():
    g = make(
        [{"id": "m", "type": "make_mask", "params": {"image": None}}, {"id": "o", "type": "output"}],
        [edge("m", "mask", "o", "pictures")],
    )
    with pytest.raises(GraphError, match="has no input 'pictures'"):
        g.validate(REGISTRY)


def test_single_input_port_rejects_two_connections():
    nodes = [
        {"id": "a", "type": "make_mask", "params": {"image": None}},
        {"id": "b", "type": "make_mask", "params": {"image": None}},
        {"id": "c", "type": "make_mask"},
    ]
    g = make(nodes, [edge("a", "mask", "c", "image"), edge("b", "mask", "c", "image")])
    with pytest.raises(GraphError, match="accepts one connection"):
        g.validate(REGISTRY)


def test_required_input_must_be_connected():
    with pytest.raises(GraphError, match="required input 'image'"):
        make([{"id": "m", "type": "make_mask"}]).validate(REGISTRY)


def test_input_node_outputs_come_from_its_fields():
    g = make(
        [
            {"id": "in", "type": "input", "params": {"fields": {"picture": {"type": "image"}}}},
            {"id": "m", "type": "make_mask"},
        ],
        [edge("in", "picture", "m", "image")],
    )
    g.validate(REGISTRY)  # 'picture' exists because the form declares it
