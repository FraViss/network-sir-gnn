"""CLI demo for network-coupled SIR epidemic spreading on complex networks."""

from network_sir.graphs import (
    barabasi_albert_graph,
    erdos_renyi_graph,
    graph_summary,
    watts_strogatz_graph,
)
from network_sir.sir_model import NetworkSIR
from network_sir.spectral import compare_topologies, epidemic_threshold, principal_eigenvalue


def main() -> None:
    print("=== network-sir-gnn: Epidemic Spreading on Complex Networks ===")
    print()

    er = erdos_renyi_graph(n=200, p=0.05, seed=42)
    ba = barabasi_albert_graph(n=200, m=3, seed=42)
    ws = watts_strogatz_graph(n=200, k=6, p=0.1, seed=42)

    topologies = {
        "Erdos-Renyi": er,
        "Barabasi-Albert": ba,
        "Watts-Strogatz": ws,
    }

    print("Graph summaries (seed=42):")
    for name, graph in topologies.items():
        summary = graph_summary(graph)
        print(f"  {name}:")
        print(f"    nodes={summary['n_nodes']}, edges={summary['n_edges']}, "
              f"avg_degree={summary['average_degree']:.2f}, "
              f"clustering={summary['average_clustering']:.3f}, "
              f"connected={summary['is_connected']}")
    print()

    comparison = compare_topologies(topologies, gamma=0.1)
    print("Topology comparison:")
    print(comparison.to_string(index=False))
    print()

    gamma = 0.1
    beta = 0.3
    model = NetworkSIR(ba, beta=beta, gamma=gamma)
    result = model.simulate(
        initial_infected=[0, 1, 2],
        t_span=(0, 80),
        n_points=300,
    )

    mean_i = result["I"].mean(axis=1)
    peak_index = int(mean_i.argmax())
    peak_time = result["time"][peak_index]
    peak_size = float(mean_i.max())
    final_size = float(result["R"][:, -1].mean())

    print("Barabasi-Albert simulation (beta=0.3, gamma=0.1):")
    print(f"  Peak infection time:  {peak_time:.2f}")
    print(f"  Peak infection size:  {peak_size:.4f}")
    print(f"  Final epidemic size:  {final_size:.4f}")
    print()

    print("Spectral epidemic thresholds (gamma=0.1):")
    for name, graph in topologies.items():
        lambda_max = principal_eigenvalue(graph)
        beta_c = epidemic_threshold(graph, gamma)
        print(f"  {name}: lambda_max={lambda_max:.3f}, beta_c={beta_c:.4f}")
    print()

    print("Run demo.ipynb for full visualizations and analysis.")


if __name__ == "__main__":
    main()
