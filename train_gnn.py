"""End-to-end Part 3 training pipeline for the epidemic GNN."""

from pathlib import Path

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
    train_model,
)
from network_sir.graphs import (
    barabasi_albert_graph,
    erdos_renyi_graph,
    watts_strogatz_graph,
)
from network_sir.sir_model import NetworkSIR


def main() -> None:
    print("=== network-sir-gnn: Part 3 - GNN Training ===")
    print()

    er = erdos_renyi_graph(n=200, p=0.05, seed=42)
    ba = barabasi_albert_graph(n=200, m=3, seed=42)
    ws = watts_strogatz_graph(n=200, k=6, p=0.1, seed=42)

    beta_values = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    gamma = 0.1
    initial_infected_options = [[0], [10, 20], [50, 100, 150], [199]]
    t_span = (0, 80)
    n_points = 120

    print("Generating training data...")
    data = generate_training_data(
        {"ER": er, "BA": ba, "WS": ws},
        beta_values=beta_values,
        gamma=gamma,
        initial_infected_options=initial_infected_options,
        t_span=t_span,
        n_points=n_points,
    )

    print("Sample counts per topology:")
    for name, entry in data.items():
        print(f"  {name}: {entry['X'].shape[0]} samples")
    print()

    train_data, test_data = train_test_split_samples(
        data, test_fraction=0.2, seed=42
    )

    model = EpidemicGNN(in_dim=3, hidden_dim=32, out_dim=3, num_layers=3)
    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print()

    print("Training...")
    history = train_model(
        model,
        train_data,
        test_data,
        num_epochs=60,
        batch_size=128,
        lr=1e-3,
        print_every=10,
    )
    print()
    print(
        f"Final train_loss={history['train_loss'][-1]:.6f}, "
        f"test_loss={history['test_loss'][-1]:.6f}"
    )
    print()

    print("One-step test evaluation:")
    one_step = evaluate_one_step(model, test_data)
    for name, mse in one_step.items():
        print(f"  {name}: MSE = {mse:.6e}")
    print()

    print("Rollout evaluation on BA (beta=0.3, seeds=[0,1,2])...")
    ba_result = NetworkSIR(ba, beta=0.3, gamma=0.1).simulate(
        initial_infected=[0, 1, 2],
        t_span=t_span,
        n_points=n_points,
    )
    true_trajectory = torch.FloatTensor(
        np.stack(
            [ba_result["S"], ba_result["I"], ba_result["R"]], axis=-1
        )
    )
    ba_adjacency_norm = torch.FloatTensor(normalize_adjacency(ba))
    rollout = evaluate_rollout(model, ba_adjacency_norm, true_trajectory)

    report_steps = [5, 20, 50, 100, n_points - 1]
    print("  step | MSE        | conservation_violation")
    for step in report_steps:
        if step >= n_points:
            continue
        print(
            f"  {step:4d} | "
            f"{rollout['mse_per_step'][step]:.6e} | "
            f"{rollout['conservation_violation_per_step'][step]:.6e}"
        )
    print()

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "epidemic_gnn.pt"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved trained model to {checkpoint_path}")
    print()
    print("Run tests with: uv run pytest tests/test_gnn_train.py")


if __name__ == "__main__":
    main()
