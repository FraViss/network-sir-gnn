"""Tests for spectral epidemic threshold analysis."""

import networkx as nx
import numpy as np

from network_sir.graphs import barabasi_albert_graph, erdos_renyi_graph, watts_strogatz_graph
from network_sir.spectral import (
    compare_topologies,
    epidemic_threshold,
    principal_eigenvalue,
    spectral_gap,
    threshold_sweep,
)


def test_principal_eigenvalue_complete_graph() -> None:
    """Complete graph K_n has λ_max = n - 1."""
    graph = nx.complete_graph(10)
    assert np.isclose(principal_eigenvalue(graph), 9.0, atol=1e-6)


def test_epidemic_threshold_formula() -> None:
    """β_c should equal gamma / λ_max."""
    graph = nx.erdos_renyi_graph(30, 0.15, seed=7)
    gamma = 0.1
    lambda_max = principal_eigenvalue(graph)
    assert np.isclose(epidemic_threshold(graph, gamma), gamma / lambda_max)


def test_spectral_gap_positive() -> None:
    """Spectral gap should be non-negative for connected graphs."""
    graph = nx.watts_strogatz_graph(40, 4, 0.2, seed=3)
    assert spectral_gap(graph) >= 0.0


def test_threshold_sweep_monotonic() -> None:
    """Final epidemic size should be non-decreasing in beta."""
    graph = barabasi_albert_graph(n=50, m=3, seed=42)
    beta_values = np.linspace(0.01, 0.5, 5)
    result = threshold_sweep(
        graph,
        gamma=0.1,
        beta_values=beta_values,
        initial_infected=[0],
        t_span=(0, 100),
        n_points=200,
    )

    diffs = np.diff(result["final_sizes"])
    assert np.all(diffs >= -1e-4)


def test_compare_topologies_shape() -> None:
    """compare_topologies should return expected columns and one row per graph."""
    graphs = {
        "erdos_renyi": erdos_renyi_graph(n=50, p=0.08, seed=1),
        "barabasi_albert": barabasi_albert_graph(n=50, m=3, seed=2),
        "watts_strogatz": watts_strogatz_graph(n=50, k=6, p=0.1, seed=3),
    }
    df = compare_topologies(graphs, gamma=0.1)

    expected_columns = [
        "topology",
        "n_nodes",
        "n_edges",
        "mean_degree",
        "lambda_max",
        "spectral_gap",
        "epidemic_threshold",
        "clustering_coefficient",
    ]
    assert list(df.columns) == expected_columns
    assert len(df) == 3
