"""Tests for network SIR dynamics and graph utilities."""

import networkx as nx
import numpy as np

from network_sir.graphs import graph_summary
from network_sir.sir_model import NetworkSIR, validate_complete_graph_reduction


def test_conservation_law() -> None:
    """S + I + R should remain approximately 1 at every node and timestep."""
    graph = nx.erdos_renyi_graph(30, 0.1, seed=42)
    model = NetworkSIR(graph, beta=0.3, gamma=0.1)
    result = model.simulate(initial_infected=[0], n_points=100)

    total = result["S"] + result["I"] + result["R"]
    assert np.allclose(total, 1.0, atol=1e-3)


def test_no_infection_with_zero_beta() -> None:
    """With beta=0, infection should not spread beyond initial seed nodes."""
    graph = nx.path_graph(20)
    model = NetworkSIR(graph, beta=0.0, gamma=0.0)
    result = model.simulate(initial_infected=[0, 5], n_points=50)

    assert np.allclose(result["I"][:, 0], 0.99)
    assert np.allclose(result["I"][:, 5], 0.99)
    assert np.allclose(result["I"][:, 1:5], 0.0)
    assert np.allclose(result["I"][:, 6:], 0.0)


def test_graph_summary() -> None:
    """graph_summary should report expected keys and counts for a small graph."""
    graph = nx.karate_club_graph()
    summary = graph_summary(graph)

    assert set(summary) == {
        "n_nodes",
        "n_edges",
        "average_degree",
        "average_clustering",
        "is_connected",
    }
    assert summary["n_nodes"] == graph.number_of_nodes()
    assert summary["n_edges"] == graph.number_of_edges()
    assert summary["is_connected"] is True


def test_complete_graph_reduction() -> None:
    """Complete-graph network aggregate should match scaled mean-field SIR."""
    result = validate_complete_graph_reduction(n=50, beta=0.3, gamma=0.1)

    network = result["network_aggregate"]
    mean_field = result["mean_field"]

    assert np.allclose(network["time"], mean_field["time"])
    assert np.allclose(network["S"], mean_field["S"], atol=0.05)
    assert np.allclose(network["I"], mean_field["I"], atol=0.05)
    assert np.allclose(network["R"], mean_field["R"], atol=0.05)
