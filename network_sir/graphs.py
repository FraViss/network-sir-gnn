"""Synthetic graph generators for epidemic spreading experiments."""

import networkx as nx


def erdos_renyi_graph(
    n: int = 200, p: float = 0.05, seed: int | None = None
) -> nx.Graph:
    """Generate a random Erdős–Rényi graph.

    Each possible edge appears independently with probability ``p``, producing
    networks similar to loosely connected social groups or communication meshes
    where links form at random.

    Args:
        n: Number of nodes.
        p: Edge probability between any pair of nodes.
        seed: Random seed for reproducibility.

    Returns:
        An undirected Erdős–Rényi graph with ``n`` nodes.
    """
    return nx.erdos_renyi_graph(n, p, seed=seed)


def barabasi_albert_graph(
    n: int = 200, m: int = 3, seed: int | None = None
) -> nx.Graph:
    """Generate a scale-free Barabási–Albert graph.

    New nodes attach preferentially to high-degree hubs, yielding heavy-tailed
    degree distributions seen in social media, citation, and web hyperlink
    networks.

    Args:
        n: Number of nodes.
        m: Number of edges attached to each new node during growth.
        seed: Random seed for reproducibility.

    Returns:
        An undirected Barabási–Albert graph with ``n`` nodes.
    """
    return nx.barabasi_albert_graph(n, m, seed=seed)


def watts_strogatz_graph(
    n: int = 200, k: int = 6, p: float = 0.1, seed: int | None = None
) -> nx.Graph:
    """Generate a small-world Watts–Strogatz graph.

    Starts from a regular ring lattice and rewires edges with probability ``p``,
    producing high clustering with short path lengths, as in neural networks
    and small communities linked by long-range ties.

    Args:
        n: Number of nodes.
        k: Each node is joined with its ``k`` nearest neighbors in a ring
            topology before rewiring.
        p: Probability of rewiring each edge.
        seed: Random seed for reproducibility.

    Returns:
        An undirected Watts–Strogatz graph with ``n`` nodes.
    """
    return nx.watts_strogatz_graph(n, k, p, seed=seed)


def graph_summary(G: nx.Graph) -> dict:
    """Return basic topology statistics for comparing graph ensembles.

    Args:
        G: Input graph.

    Returns:
        Dictionary with node count, edge count, average degree, average
        clustering coefficient, and connectivity flag.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    degrees = dict(G.degree())
    average_degree = sum(degrees.values()) / n_nodes if n_nodes > 0 else 0.0

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "average_degree": average_degree,
        "average_clustering": nx.average_clustering(G),
        "is_connected": nx.is_connected(G),
    }
