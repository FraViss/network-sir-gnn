"""From-scratch message-passing GNN for epidemic state prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MeanAggregationLayer(nn.Module):
    """GraphSAGE-style mean-aggregation message-passing layer.

    Each node updates its representation by combining a learned transform of
    its own features with a learned transform of the average of its neighbors'
    features (via the precomputed ``D^{-1} A`` matrix).
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        """Initialize self and neighbor linear transforms.

        Args:
            in_dim: Input feature dimension per node.
            out_dim: Output feature dimension per node.
        """
        super().__init__()
        self.lin_neigh = nn.Linear(in_dim, out_dim)
        self.lin_self = nn.Linear(in_dim, out_dim)

    def forward(self, H: torch.Tensor, adjacency_norm: torch.Tensor) -> torch.Tensor:
        """Apply mean-aggregation message passing.

        Args:
            H: Node features of shape ``(batch, n_nodes, in_dim)``.
            adjacency_norm: Shared ``D^{-1} A`` of shape ``(n_nodes, n_nodes)``.

        Returns:
            Updated features of shape ``(batch, n_nodes, out_dim)``.
        """
        neighbor_agg = torch.einsum("ij,bjf->bif", adjacency_norm, H)
        return self.lin_neigh(neighbor_agg) + self.lin_self(H)


class EpidemicGNN(nn.Module):
    """Message-passing GNN that predicts next-step SIR node states.

    Input features are the three compartment fractions ``(S_i, I_i, R_i)`` at
    time ``t``; the output is the predicted state at ``t+1``. Stacking
    ``num_layers`` mean-aggregation layers lets information propagate from
    ``k``-hop neighborhoods after ``k`` layers — with ``num_layers=3``, each
    node's prediction is informed by its neighbors' neighbors' neighbors.
    """

    def __init__(
        self,
        in_dim: int = 3,
        hidden_dim: int = 32,
        out_dim: int = 3,
        num_layers: int = 3,
    ) -> None:
        """Build a stack of mean-aggregation layers.

        Layer widths follow ``[in_dim -> hidden_dim -> ... -> hidden_dim -> out_dim]``.

        Args:
            in_dim: Input feature dimension (default 3 for S, I, R).
            hidden_dim: Hidden layer width.
            out_dim: Output dimension (default 3 for predicted next state).
            num_layers: Number of message-passing layers.
        """
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            [
                MeanAggregationLayer(dims[i], dims[i + 1])
                for i in range(num_layers)
            ]
        )

    def forward(self, H: torch.Tensor, adjacency_norm: torch.Tensor) -> torch.Tensor:
        """Predict next-step node states.

        ReLU is applied after every layer except the last, whose raw linear
        output is the continuous ``(S, I, R)`` regression target.

        Args:
            H: Node states of shape ``(batch, n_nodes, in_dim)``.
            adjacency_norm: Shared ``D^{-1} A`` of shape ``(n_nodes, n_nodes)``.

        Returns:
            Predicted next states of shape ``(batch, n_nodes, out_dim)``.
        """
        for i, layer in enumerate(self.layers):
            H = layer(H, adjacency_norm)
            if i < len(self.layers) - 1:
                H = F.relu(H)
        return H
