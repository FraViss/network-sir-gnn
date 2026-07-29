"""Dataset generation for learning network-coupled SIR dynamics with a GNN."""

import networkx as nx
import numpy as np
import torch


def normalize_adjacency(G: nx.Graph) -> np.ndarray:
    """Return the mean-aggregation normalized adjacency ``D^{-1} A``.

    Each row of the result averages over a node's neighbors (GraphSAGE-style
    mean aggregation). This parallels the physical coupling term
    ``sum_j(A_ij * I_j)`` from the network SIR ODE, except here neighbor
    influence is degree-normalized (averaging) rather than raw-summed.
    Self-loops are omitted: self-information is handled separately by the
    model's own linear branch.

    Isolated nodes (degree 0) get a zero aggregation row so that the matrix
    stays finite (no division by zero).

    Args:
        G: Undirected contact network.

    Returns:
        Float32 array of shape ``(n, n)`` representing ``D^{-1} A``.
    """
    adjacency = nx.to_numpy_array(G, dtype=np.float32)
    degree = adjacency.sum(axis=1)
    degree_inv = np.zeros_like(degree)
    nonzero = degree > 0
    degree_inv[nonzero] = 1.0 / degree[nonzero]
    return (degree_inv[:, np.newaxis] * adjacency).astype(np.float32)


def generate_training_data(
    graphs: dict[str, nx.Graph],
    beta_values: list[float],
    gamma: float,
    initial_infected_options: list[list[int]],
    t_span: tuple[float, float] = (0, 80),
    n_points: int = 300,
) -> dict[str, dict]:
    """Simulate network SIR trajectories and extract consecutive state pairs.

    For each topology, every ``(beta, initial_infected)`` combination is
    simulated. States ``(S, I, R)`` at consecutive timesteps become supervised
    pairs ``(X_t, Y_{t+1})`` for the GNN.

    Args:
        graphs: Mapping from topology name to contact graph.
        beta_values: Infection rates to sweep.
        gamma: Recovery rate.
        initial_infected_options: List of seed-node configurations.
        t_span: Integration interval for each simulation.
        n_points: Number of time samples per simulation.

    Returns:
        Dict keyed by topology name. Each entry contains
        ``adjacency_norm``, ``X``, and ``Y`` as ``torch.FloatTensor``.
    """
    from network_sir.sir_model import NetworkSIR

    data: dict[str, dict] = {}
    n_betas = len(beta_values)
    n_seeds = len(initial_infected_options)

    for topology_name, graph in graphs.items():
        print(
            f"Generating data for {topology_name}: "
            f"{n_betas} betas x {n_seeds} seed sets..."
        )
        adjacency_norm = normalize_adjacency(graph)
        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []

        for beta in beta_values:
            for initial_infected in initial_infected_options:
                model = NetworkSIR(graph, beta=beta, gamma=gamma)
                result = model.simulate(
                    initial_infected=initial_infected,
                    t_span=t_span,
                    n_points=n_points,
                )
                # (n_points, n_nodes, 3)
                states = np.stack(
                    [result["S"], result["I"], result["R"]], axis=-1
                ).astype(np.float32)
                x_list.append(states[:-1])
                y_list.append(states[1:])

        data[topology_name] = {
            "adjacency_norm": torch.FloatTensor(adjacency_norm),
            "X": torch.FloatTensor(np.concatenate(x_list, axis=0)),
            "Y": torch.FloatTensor(np.concatenate(y_list, axis=0)),
        }

    return data


def train_test_split_samples(
    data_by_topology: dict,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[dict, dict]:
    """Shuffle and split sample pairs into train/test sets per topology.

    The adjacency matrix is shared unchanged between train and test entries
    for each topology (same graph, different trajectory samples).

    Args:
        data_by_topology: Output of ``generate_training_data``.
        test_fraction: Fraction of samples reserved for testing.
        seed: Random seed for reproducible shuffling.

    Returns:
        ``(train_data, test_data)`` with the same structure as the input.
    """
    rng = np.random.RandomState(seed)
    train_data: dict = {}
    test_data: dict = {}

    for topology_name, entry in data_by_topology.items():
        n_samples = entry["X"].shape[0]
        indices = rng.permutation(n_samples)
        n_test = int(round(n_samples * test_fraction))
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]

        adjacency_norm = entry["adjacency_norm"]
        train_data[topology_name] = {
            "adjacency_norm": adjacency_norm,
            "X": entry["X"][train_idx],
            "Y": entry["Y"][train_idx],
        }
        test_data[topology_name] = {
            "adjacency_norm": adjacency_norm,
            "X": entry["X"][test_idx],
            "Y": entry["Y"][test_idx],
        }

    return train_data, test_data
