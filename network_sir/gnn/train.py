"""Training loop and evaluation for the epidemic GNN."""

import numpy as np
import torch
import torch.nn as nn


def train_model(
    model: nn.Module,
    train_data: dict,
    test_data: dict | None = None,
    num_epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    print_every: int = 10,
) -> dict:
    """Train an EpidemicGNN with mini-batch MSE on consecutive state pairs.

    Iterates over each topology in ``train_data``, shuffling samples each epoch
    and updating the model with Adam. When ``test_data`` is provided, reports
    a no-gradient test loss after every epoch.

    Args:
        model: GNN to train.
        train_data: Topology-keyed dict with ``X``, ``Y``, ``adjacency_norm``.
        test_data: Optional held-out data with the same structure.
        num_epochs: Number of training epochs.
        batch_size: Mini-batch size per topology.
        lr: Adam learning rate.
        weight_decay: Adam L2 regularization.
        print_every: Print interval (in epochs).

    Returns:
        History dict with ``epoch``, ``train_loss``, and ``test_loss`` lists.
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    criterion = nn.MSELoss()

    history: dict = {
        "epoch": [],
        "train_loss": [],
        "test_loss": [] if test_data is not None else None,
    }

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for topology_name, entry in train_data.items():
            X = entry["X"]
            Y = entry["Y"]
            adjacency_norm = entry["adjacency_norm"]
            n_samples = X.shape[0]
            indices = torch.randperm(n_samples)

            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                X_batch = X[batch_idx]
                Y_batch = Y[batch_idx]

                optimizer.zero_grad()
                pred = model(X_batch, adjacency_norm)
                loss = criterion(pred, Y_batch)
                loss.backward()
                optimizer.step()

                batch_n = X_batch.shape[0]
                total_loss += loss.item() * batch_n
                total_samples += batch_n

        train_loss = total_loss / max(total_samples, 1)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)

        test_loss = None
        if test_data is not None:
            test_metrics = evaluate_one_step(model, test_data)
            test_loss = test_metrics["overall"]
            history["test_loss"].append(test_loss)

        if epoch % print_every == 0 or epoch == 1:
            if test_loss is not None:
                print(
                    f"Epoch {epoch}: train_loss={train_loss:.6f} "
                    f"test_loss={test_loss:.6f}"
                )
            else:
                print(f"Epoch {epoch}: train_loss={train_loss:.6f}")

    return history


def evaluate_one_step(model: nn.Module, data: dict) -> dict:
    """Compute one-step MSE for each topology and a sample-weighted overall.

    Args:
        model: Trained (or untrained) GNN.
        data: Topology-keyed dict with ``X``, ``Y``, ``adjacency_norm``.

    Returns:
        Dict mapping topology name to MSE float, plus ``overall``.
    """
    criterion = nn.MSELoss()
    model.eval()
    results: dict[str, float] = {}
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for topology_name, entry in data.items():
            pred = model(entry["X"], entry["adjacency_norm"])
            mse = criterion(pred, entry["Y"]).item()
            results[topology_name] = mse
            n = entry["X"].shape[0]
            total_loss += mse * n
            total_samples += n

    results["overall"] = total_loss / max(total_samples, 1)
    return results


def rollout_predict(
    model: nn.Module,
    adjacency_norm: torch.Tensor,
    initial_state: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Autoregressive multi-step prediction from an initial node state.

    Starts from ``initial_state`` and feeds each prediction back as the next
    input for ``n_steps`` iterations.

    Args:
        model: Trained GNN (set to eval mode internally).
        adjacency_norm: ``D^{-1} A`` of shape ``(n_nodes, n_nodes)``.
        initial_state: Starting state of shape ``(n_nodes, 3)``.
        n_steps: Number of autoregressive steps to take.

    Returns:
        Trajectory tensor of shape ``(n_steps + 1, n_nodes, 3)``, including
        the initial state at index 0.
    """
    model.eval()
    states = [initial_state.detach()]
    current = initial_state.unsqueeze(0)  # (1, n_nodes, 3)

    with torch.no_grad():
        for _ in range(n_steps):
            current = model(current, adjacency_norm)
            states.append(current.squeeze(0))

    return torch.stack(states, dim=0)


def evaluate_rollout(
    model: nn.Module,
    adjacency_norm: torch.Tensor,
    true_trajectory: torch.Tensor,
) -> dict:
    """Compare an autoregressive rollout against a true simulation trajectory.

    Also tracks how much the predicted states violate the physical
    conservation law ``S + I + R = 1`` over time (training does not enforce it).

    Args:
        model: Trained GNN.
        adjacency_norm: ``D^{-1} A`` for the contact graph.
        true_trajectory: Ground-truth states of shape ``(T, n_nodes, 3)``.

    Returns:
        Dict with ``mse_per_step`` and ``conservation_violation_per_step``
        arrays of length ``T``.
    """
    n_timesteps = true_trajectory.shape[0]
    predicted = rollout_predict(
        model,
        adjacency_norm,
        true_trajectory[0],
        n_steps=n_timesteps - 1,
    )

    mse_per_step = (
        ((predicted - true_trajectory) ** 2)
        .mean(dim=(1, 2))
        .cpu()
        .numpy()
    )

    compartment_sum = predicted.sum(dim=-1)  # (T, n_nodes)
    conservation_violation_per_step = (
        (compartment_sum - 1.0).abs().mean(dim=1).cpu().numpy()
    )

    return {
        "mse_per_step": mse_per_step,
        "conservation_violation_per_step": conservation_violation_per_step,
    }
