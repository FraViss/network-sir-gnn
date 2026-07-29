"""Spectral graph theory tools for epidemic threshold analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def principal_eigenvalue(G: nx.Graph) -> float:
    """Return the largest adjacency eigenvalue λ_max of graph ``G``.

    λ_max measures how strongly the most connected part of the network can
    amplify interactions. Hub-dominated topologies such as Barabási–Albert
    graphs push λ_max upward, making them more vulnerable to large outbreaks
    at a given per-edge infection rate.

    Args:
        G: Input undirected graph.

    Returns:
        Principal eigenvalue of the adjacency matrix.
    """
    adjacency = nx.to_numpy_array(G, dtype=float)
    eigenvalues = np.linalg.eigh(adjacency)[0]
    return float(eigenvalues[-1])


def epidemic_threshold(G: nx.Graph, gamma: float) -> float:
    """Return the N-intertwined epidemic threshold β_c = γ / λ_max.

    In the network-coupled SIR model, outbreaks spread when β > β_c and die
    out when β < β_c. This threshold follows from the N-intertwined mean-field
    approximation (Van Mieghem et al., 2009).

    Args:
        G: Contact network.
        gamma: Recovery rate.

    Returns:
        Critical per-edge infection rate β_c.
    """
    lambda_max = principal_eigenvalue(G)
    return gamma / lambda_max


def spectral_gap(G: nx.Graph) -> float:
    """Return the adjacency spectral gap λ_max - λ_2.

    The gap reflects how quickly diffusive processes mix on the network. A
    larger gap is associated with faster mixing and, once above threshold,
    faster epidemic propagation through the graph.

    Args:
        G: Input undirected graph.

    Returns:
        Difference between the two largest adjacency eigenvalues.
    """
    adjacency = nx.to_numpy_array(G, dtype=float)
    eigenvalues = np.sort(np.linalg.eigh(adjacency)[0])[::-1]
    return float(eigenvalues[0] - eigenvalues[1])


def compare_topologies(graphs: dict[str, nx.Graph], gamma: float = 0.1) -> pd.DataFrame:
    """Compare spectral and structural properties across network topologies.

    Args:
        graphs: Mapping from topology label to graph instance.
        gamma: Recovery rate used to compute epidemic thresholds.

    Returns:
        DataFrame with one row per topology and columns ``topology``,
        ``n_nodes``, ``n_edges``, ``mean_degree``, ``lambda_max``,
        ``spectral_gap``, ``epidemic_threshold``, and ``clustering_coefficient``.
    """
    import pandas as pd

    rows: list[dict] = []
    for name, graph in graphs.items():
        n_nodes = graph.number_of_nodes()
        n_edges = graph.number_of_edges()
        mean_degree = (2 * n_edges / n_nodes) if n_nodes > 0 else 0.0
        lambda_max = principal_eigenvalue(graph)

        rows.append(
            {
                "topology": name,
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "mean_degree": mean_degree,
                "lambda_max": lambda_max,
                "spectral_gap": spectral_gap(graph),
                "epidemic_threshold": gamma / lambda_max,
                "clustering_coefficient": nx.average_clustering(graph),
            }
        )

    return pd.DataFrame(rows)


def threshold_sweep(
    G: nx.Graph,
    gamma: float,
    beta_values: np.ndarray,
    initial_infected: list[int],
    t_span: tuple = (0, 100),
    n_points: int = 300,
) -> dict:
    """Sweep infection rate and record final epidemic size versus β_c.

    For each ``beta``, runs a ``NetworkSIR`` simulation and records the mean
    final recovered fraction ``R[:, -1].mean()`` as the epidemic size. The
    theoretical threshold ``beta_c = gamma / lambda_max`` is included for
    comparison with the empirical phase transition.

    Args:
        G: Contact network.
        gamma: Recovery rate.
        beta_values: Array of infection rates to evaluate.
        initial_infected: Seed nodes for each simulation.
        t_span: Integration interval passed to the ODE solver.
        n_points: Number of time samples per simulation.

    Returns:
        Dictionary with ``beta_values``, ``final_sizes``, and ``beta_c``.
    """
    from network_sir.sir_model import NetworkSIR

    beta_c = epidemic_threshold(G, gamma)
    final_sizes = np.empty(len(beta_values))

    for index, beta in enumerate(beta_values):
        model = NetworkSIR(G, beta=float(beta), gamma=gamma)
        result = model.simulate(
            initial_infected=initial_infected,
            t_span=t_span,
            n_points=n_points,
        )
        final_sizes[index] = result["R"][:, -1].mean()

    return {
        "beta_values": beta_values,
        "final_sizes": final_sizes,
        "beta_c": beta_c,
    }
