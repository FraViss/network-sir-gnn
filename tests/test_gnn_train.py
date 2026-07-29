"""Tests for GNN training and evaluation utilities."""

import networkx as nx
import numpy as np
import torch

from network_sir.gnn.dataset import (
    generate_training_data,
    normalize_adjacency,
    train_test_split_samples,
)
from network_sir.gnn.model import EpidemicGNN
from network_sir.gnn.train import (
    evaluate_one_step,
    evaluate_rollout,
    rollout_predict,
    train_model,
)


def test_train_model_loss_decreases() -> None:
    """Training loss should drop over a short run on tiny synthetic data."""
    graph = nx.erdos_renyi_graph(n=15, p=0.3, seed=1)
    data = generate_training_data(
        graphs={"er": graph},
        beta_values=[0.3],
        gamma=0.1,
        initial_infected_options=[[0]],
        t_span=(0, 20),
        n_points=40,
    )
    train_data, _ = train_test_split_samples(data, test_fraction=0.2, seed=42)

    model = EpidemicGNN(in_dim=3, hidden_dim=8, out_dim=3, num_layers=2)
    history = train_model(
        model,
        train_data,
        test_data=None,
        num_epochs=30,
        batch_size=16,
        lr=1e-2,
        print_every=100,
    )

    assert history["train_loss"][-1] < history["train_loss"][0]


def test_rollout_predict_shape() -> None:
    """Rollout should return (n_steps + 1, n_nodes, 3)."""
    graph = nx.erdos_renyi_graph(n=15, p=0.3, seed=1)
    adjacency_norm = torch.FloatTensor(normalize_adjacency(graph))
    model = EpidemicGNN(in_dim=3, hidden_dim=8, out_dim=3, num_layers=2)
    initial_state = torch.randn(15, 3)

    trajectory = rollout_predict(
        model, adjacency_norm, initial_state, n_steps=10
    )
    assert trajectory.shape == (11, 15, 3)


def test_evaluate_one_step_keys() -> None:
    """evaluate_one_step should return per-topology MSE plus overall."""
    n_nodes = 8
    n_samples = 20
    fake_data = {
        "topo_a": {
            "adjacency_norm": torch.eye(n_nodes),
            "X": torch.randn(n_samples, n_nodes, 3),
            "Y": torch.randn(n_samples, n_nodes, 3),
        },
        "topo_b": {
            "adjacency_norm": torch.eye(n_nodes),
            "X": torch.randn(n_samples, n_nodes, 3),
            "Y": torch.randn(n_samples, n_nodes, 3),
        },
    }
    model = EpidemicGNN(in_dim=3, hidden_dim=8, out_dim=3, num_layers=2)
    results = evaluate_one_step(model, fake_data)

    assert set(results.keys()) == {"topo_a", "topo_b", "overall"}
    for value in results.values():
        assert isinstance(value, float)


def test_evaluate_rollout_conservation_metric() -> None:
    """Conservation violation array should have length T and be non-negative."""
    n_timesteps = 25
    n_nodes = 10
    graph = nx.erdos_renyi_graph(n=n_nodes, p=0.4, seed=2)
    adjacency_norm = torch.FloatTensor(normalize_adjacency(graph))

    # Construct a physically valid trajectory with S+I+R = 1
    s = torch.rand(n_timesteps, n_nodes)
    i = torch.rand(n_timesteps, n_nodes) * 0.3
    r = 1.0 - s - i
    # Renormalize in case of negatives from random draw
    total = s + i + torch.clamp(r, min=0.0)
    s = s / total
    i = i / total
    r = torch.clamp(r, min=0.0) / total
    true_trajectory = torch.stack([s, i, r], dim=-1)

    model = EpidemicGNN(in_dim=3, hidden_dim=8, out_dim=3, num_layers=2)
    result = evaluate_rollout(model, adjacency_norm, true_trajectory)

    assert len(result["mse_per_step"]) == n_timesteps
    assert len(result["conservation_violation_per_step"]) == n_timesteps
    assert np.all(result["conservation_violation_per_step"] >= 0.0)
