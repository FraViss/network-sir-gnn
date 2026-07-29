"""Tests for GNN dataset generation utilities."""

import networkx as nx
import numpy as np
import torch

from network_sir.gnn.dataset import (
    generate_training_data,
    normalize_adjacency,
    train_test_split_samples,
)


def test_normalize_adjacency_rows() -> None:
    """Rows of D^{-1} A should sum to 1 for nodes with positive degree."""
    graph = nx.karate_club_graph()
    adj_norm = normalize_adjacency(graph)
    degrees = dict(graph.degree())

    for node in graph.nodes():
        if degrees[node] > 0:
            assert np.allclose(adj_norm[node].sum(), 1.0, atol=1e-5)


def test_normalize_adjacency_isolated_node() -> None:
    """Isolated nodes must get an all-zero aggregation row (no NaN/inf)."""
    graph = nx.Graph()
    graph.add_edges_from([(1, 2), (2, 3)])
    graph.add_node(0)  # isolated

    # Relabel so nodes are 0..n-1 contiguous for matrix indexing
    graph = nx.convert_node_labels_to_integers(graph)
    # After conversion, find which node is isolated
    isolated = [n for n in graph.nodes() if graph.degree(n) == 0]
    assert len(isolated) == 1
    iso = isolated[0]

    adj_norm = normalize_adjacency(graph)
    assert not np.any(np.isnan(adj_norm))
    assert not np.any(np.isinf(adj_norm))
    assert np.allclose(adj_norm[iso], 0.0)


def test_generate_training_data_shapes() -> None:
    """Generated tensors should have expected shapes for a tiny simulation."""
    graph = nx.erdos_renyi_graph(n=15, p=0.3, seed=1)
    data = generate_training_data(
        graphs={"er": graph},
        beta_values=[0.3],
        gamma=0.1,
        initial_infected_options=[[0]],
        t_span=(0, 20),
        n_points=50,
    )

    assert "er" in data
    entry = data["er"]
    assert entry["adjacency_norm"].shape == (15, 15)
    assert entry["X"].shape == (49, 15, 3)
    assert entry["Y"].shape == (49, 15, 3)


def test_train_test_split_samples() -> None:
    """Train/test split should respect test_fraction and share adjacency."""
    graph = nx.erdos_renyi_graph(n=15, p=0.3, seed=1)
    data = generate_training_data(
        graphs={"er": graph},
        beta_values=[0.3],
        gamma=0.1,
        initial_infected_options=[[0]],
        t_span=(0, 20),
        n_points=50,
    )

    train_data, test_data = train_test_split_samples(
        data, test_fraction=0.2, seed=42
    )

    n_samples = data["er"]["X"].shape[0]
    n_test = int(round(n_samples * 0.2))
    n_train = n_samples - n_test

    assert train_data["er"]["X"].shape[0] == n_train
    assert test_data["er"]["X"].shape[0] == n_test
    assert torch.equal(
        train_data["er"]["adjacency_norm"], test_data["er"]["adjacency_norm"]
    )
