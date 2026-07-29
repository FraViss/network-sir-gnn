"""Tests for from-scratch epidemic GNN architecture."""

import networkx as nx
import torch
import torch.nn as nn

from network_sir.gnn.dataset import normalize_adjacency
from network_sir.gnn.model import EpidemicGNN, MeanAggregationLayer


def test_mean_aggregation_layer_output_shape() -> None:
    """MeanAggregationLayer should map (batch, n, in) -> (batch, n, out)."""
    graph = nx.erdos_renyi_graph(n=10, p=0.4, seed=0)
    adjacency_norm = torch.FloatTensor(normalize_adjacency(graph))
    layer = MeanAggregationLayer(in_dim=3, out_dim=8)
    H = torch.randn(4, 10, 3)

    out = layer(H, adjacency_norm)
    assert out.shape == (4, 10, 8)


def test_epidemic_gnn_output_shape() -> None:
    """EpidemicGNN should preserve batch/node dims and emit out_dim=3."""
    graph = nx.erdos_renyi_graph(n=10, p=0.4, seed=0)
    adjacency_norm = torch.FloatTensor(normalize_adjacency(graph))
    model = EpidemicGNN()
    H = torch.randn(4, 10, 3)

    out = model(H, adjacency_norm)
    assert out.shape == (4, 10, 3)


def test_gradients_flow() -> None:
    """Every parameter should receive a gradient after backward."""
    graph = nx.erdos_renyi_graph(n=10, p=0.4, seed=0)
    adjacency_norm = torch.FloatTensor(normalize_adjacency(graph))
    model = EpidemicGNN()
    H = torch.randn(4, 10, 3)
    target = torch.randn(4, 10, 3)

    pred = model(H, adjacency_norm)
    loss = nn.functional.mse_loss(pred, target)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"


def test_normalize_adjacency_used_correctly() -> None:
    """Isolated node output should come only from lin_self (zero neighbor agg)."""
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(1, 2)  # node 0 is isolated

    adj_norm = torch.FloatTensor(normalize_adjacency(graph))
    assert torch.allclose(adj_norm[0], torch.zeros(3))

    layer = MeanAggregationLayer(in_dim=3, out_dim=4)
    H = torch.randn(1, 3, 3)

    # Manual decomposition: neighbor contribution for node 0 must be zero
    neighbor_agg = torch.einsum("ij,bjf->bif", adj_norm, H)
    assert torch.allclose(neighbor_agg[0, 0], torch.zeros(3))

    out = layer(H, adj_norm)
    # With zero neighbor features, lin_neigh contributes only its bias
    expected = layer.lin_neigh(neighbor_agg) + layer.lin_self(H)
    assert torch.allclose(out[0, 0], expected[0, 0], atol=1e-6)
    assert torch.allclose(
        out[0, 0],
        layer.lin_neigh.bias + layer.lin_self(H)[0, 0],
        atol=1e-6,
    )
