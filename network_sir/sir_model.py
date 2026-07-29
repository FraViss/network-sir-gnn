"""Network-coupled and mean-field SIR epidemic models."""

import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp


class NetworkSIR:
    """N-intertwined SIR model on a fixed contact network.

    Each node carries compartment fractions ``S_i``, ``I_i``, ``R_i`` in
    ``[0, 1]`` that evolve according to a network-coupled extension of the
    classical Kermack–McKendrick SIR model. Infection pressure on node ``i``
    depends on infected neighbors weighted by the adjacency matrix. This
    formulation is closely related to the N-intertwined SIR theory of
    Van Mieghem et al.
    """

    def __init__(self, graph: nx.Graph, beta: float, gamma: float) -> None:
        """Initialize the model on a contact graph.

        Args:
            graph: Undirected contact network.
            beta: Per-edge infection rate.
            gamma: Recovery rate.
        """
        self.graph = graph
        self.beta = beta
        self.gamma = gamma
        self.n_nodes = graph.number_of_nodes()
        self.adjacency = nx.to_numpy_array(graph, dtype=float)

    def _derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """Right-hand side of the coupled ODE system.

        The state vector ``y`` has layout ``[S_1..S_n, I_1..I_n, R_1..R_n]``.

        Args:
            t: Current time (unused, required by ``solve_ivp``).
            y: Flattened state vector of shape ``(3 * n,)``.

        Returns:
            Time derivatives with the same layout as ``y``.
        """
        n = self.n_nodes
        s = y[0:n]
        i = y[n : 2 * n]

        infection_pressure = self.adjacency @ i
        ds = -self.beta * s * infection_pressure
        di = self.beta * s * infection_pressure - self.gamma * i
        dr = self.gamma * i

        return np.concatenate([ds, di, dr])

    def simulate(
        self,
        initial_infected: list[int],
        t_span: tuple[float, float] = (0, 50),
        n_points: int = 200,
    ) -> dict:
        """Integrate the network SIR dynamics from specified initial infections.

        Susceptible nodes start at ``S_i = 1``. Infected seed nodes start at
        ``I_i = 0.99`` and ``S_i = 0.01`` to avoid a degenerate zero-infection
        derivative at ``t = 0``. All nodes start with ``R_i = 0``.

        Args:
            initial_infected: Node indices seeded as infected.
            t_span: Integration interval ``(t_start, t_end)``.
            n_points: Number of time samples in the output.

        Returns:
            Dictionary with keys ``time``, ``S``, ``I``, ``R``. Compartment
            arrays have shape ``(n_points, n_nodes)``.
        """
        n = self.n_nodes
        s0 = np.ones(n)
        i0 = np.zeros(n)
        r0 = np.zeros(n)

        for node in initial_infected:
            s0[node] = 0.01
            i0[node] = 0.99

        y0 = np.concatenate([s0, i0, r0])
        t_eval = np.linspace(t_span[0], t_span[1], n_points)

        solution = solve_ivp(
            self._derivatives,
            t_span,
            y0,
            method="RK45",
            t_eval=t_eval,
        )

        states = solution.y.T
        return {
            "time": solution.t,
            "S": states[:, 0:n],
            "I": states[:, n : 2 * n],
            "R": states[:, 2 * n : 3 * n],
        }


def mean_field_sir(
    beta: float,
    gamma: float,
    s0: float = 0.99,
    i0: float = 0.01,
    t_span: tuple[float, float] = (0, 50),
    n_points: int = 200,
) -> dict:
    """Solve the classical homogeneous mean-field SIR model.

    Uses the scalar Kermack–McKendrick equations
    ``dS/dt = -beta*S*I``, ``dI/dt = beta*S*I - gamma*I``, ``dR/dt = gamma*I``
    as a well-mixed population baseline for comparison with network models.

    Args:
        beta: Infection rate in the mass-action term.
        gamma: Recovery rate.
        s0: Initial susceptible fraction.
        i0: Initial infected fraction.
        t_span: Integration interval ``(t_start, t_end)``.
        n_points: Number of time samples in the output.

    Returns:
        Dictionary with 1D arrays ``time``, ``S``, ``I``, ``R``.
    """

    def derivatives(t: float, y: np.ndarray) -> np.ndarray:
        s, i, r = y
        ds = -beta * s * i
        di = beta * s * i - gamma * i
        dr = gamma * i
        return np.array([ds, di, dr])

    y0 = np.array([s0, i0, 0.0])
    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    solution = solve_ivp(
        derivatives,
        t_span,
        y0,
        method="RK45",
        t_eval=t_eval,
    )

    return {
        "time": solution.t,
        "S": solution.y[0],
        "I": solution.y[1],
        "R": solution.y[2],
    }


def validate_complete_graph_reduction(
    n: int = 50, beta: float = 0.3, gamma: float = 0.1
) -> dict:
    """Compare network SIR on a complete graph with mean-field SIR.

    On a complete graph without self-loops, each node has ``n - 1`` neighbors.
    With homogeneous initial conditions, the node-level equations reduce to

    .. math::
        \\frac{dS}{dt} = -\\beta (n-1) S I

    so the network model with per-edge rate ``beta`` matches the classical
    mean-field model with ``beta_\\mathrm{eff} = \\beta (n - 1)``.

    Args:
        n: Number of nodes in the complete graph.
        beta: Per-edge infection rate in the network model.
        gamma: Recovery rate shared by both models.

    Returns:
        Dictionary with ``network_aggregate`` and ``mean_field`` trajectories.
        Each entry contains ``time``, ``S``, ``I``, and ``R`` arrays.
    """
    graph = nx.complete_graph(n)
    model = NetworkSIR(graph, beta=beta, gamma=gamma)

    network_result = model.simulate(
        initial_infected=list(range(n)),
        t_span=(0, 50),
        n_points=200,
    )

    network_aggregate = {
        "time": network_result["time"],
        "S": network_result["S"].mean(axis=1),
        "I": network_result["I"].mean(axis=1),
        "R": network_result["R"].mean(axis=1),
    }

    beta_effective = beta * (n - 1)
    mean_field = mean_field_sir(
        beta=beta_effective,
        gamma=gamma,
        s0=0.01,
        i0=0.99,
        t_span=(0, 50),
        n_points=200,
    )

    return {
        "network_aggregate": network_aggregate,
        "mean_field": mean_field,
    }
