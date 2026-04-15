import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict, List, Optional, Tuple
import networkx as nx



SAMPLER_STYLES = {
    "naive_mc":       {"color": "steelblue",  "marker": "o", "linestyle": "-"},
    "degree_biased":  {"color": "darkorange", "marker": "s", "linestyle": "--"},
    "inv_degree":     {"color": "green",      "marker": "^", "linestyle": "-."},
    "node2vec_style": {"color": "purple",     "marker": "D", "linestyle": ":"},
}
# RQ1 plots

def plot_decomposition(
    results: Dict[str, Tuple[List[float], List[float]]],
    sample_sizes: List[int],
    output_dir: str,
) -> None:
    """
    Plot bias and variance decomposition for RQ1.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for label, (biases, variances) in results.items():
        axes[0].plot(sample_sizes, biases, marker="o", linewidth=2, label=label)
        axes[1].plot(sample_sizes, variances, marker="s", linewidth=2, label=label)

    axes[0].axhline(y=0.0, color="r", linestyle="--", alpha=0.5)
    axes[0].set_xlabel("Number of Samples", fontsize=12)
    axes[0].set_xticks(sample_sizes)
    axes[0].set_ylabel("Absolute Bias", fontsize=12)
    axes[0].set_title("Monte Carlo Approximation Bias", fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_xlabel("Number of Samples", fontsize=12)
    axes[1].set_xticks(sample_sizes)
    axes[1].set_ylabel("Variance", fontsize=12)
    axes[1].set_title("Monte Carlo Approximation Variance", fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rq1_mse_decomposition.png"), dpi=300)
    plt.close()


def plot_error_decay(
    results: Dict[int, Dict[str, float]],
    graph_type: str,
    graph_size: int,
    output_dir: str,
) -> None:
    """
    Plot error decay (JS divergence) vs sample size for RQ1."""
    sample_sizes = sorted(results)
    js_means = [results[s]["mean_js"] for s in sample_sizes]

    plt.figure(figsize=(10, 6))
    plt.plot(sample_sizes, js_means, marker="o", linewidth=2, label="JS Divergence (averaged across nodes & trials)")

    ref = js_means[0] * np.sqrt(sample_sizes[0] / np.array(sample_sizes))
    plt.plot(sample_sizes, ref, "r--", alpha=0.5, label="O(1/√n) reference")

    plt.xlabel("Number of Samples", fontsize=12)
    plt.xticks(sample_sizes)
    plt.ylabel("Jensen-Shannon Divergence", fontsize=12)
    plt.title(f"Monte Carlo TAWE Convergence ({graph_type}, {graph_size} nodes)", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rq1_js_divergence.png"), dpi=300)
    plt.close()


def plot_scaling_analysis(
    results: Dict[Tuple[int, int], Dict[str, float]],
    output_dir: str,
    timeout: int,
) -> None:
    """
    Plot runtime scaling of exact vs MC TAWE for RQ1.
    """
    graph_sizes  = sorted({size for size, _ in results})
    walk_lengths = sorted({wl for _, wl in results})

    fig, axes = plt.subplots(1, len(walk_lengths), figsize=(5 * len(walk_lengths), 5), sharey=True)
    if len(walk_lengths) == 1:
        axes = [axes]

    for ax, walk_length in zip(axes, walk_lengths):
        exact_runtimes, approx_runtimes, timeout_x = [], [], []

        for size in graph_sizes:
            exact_val  = results[(size, walk_length)]["exact"]
            approx_val = results[(size, walk_length)]["approx"]

            if exact_val == f"timeout at {timeout}":
                exact_runtimes.append(np.nan)
                timeout_x.append(size)
            else:
                exact_runtimes.append(exact_val)

            approx_runtimes.append(approx_val)

        ax.plot(graph_sizes, exact_runtimes, marker="o", linewidth=2, label="Exact")
        ax.plot(
            graph_sizes, approx_runtimes,
            marker="s", linestyle="--", linewidth=2, label="Approx (MC)", color="orange",
        )

        if timeout_x:
            ax.scatter(
                timeout_x, [timeout + 10] * len(timeout_x),
                marker="X", s=120, color="red",
                label=f"Timeout at {timeout}s (Exact)", zorder=5,
            )

        ax.set_title(f"Walk Length = {walk_length}")
        ax.set_xlabel("Graph Size")
        ax.set_xticks(graph_sizes)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Seconds of Runtime")
    axes[0].legend()
    plt.suptitle("Runtime Scaling: Exact vs Monte Carlo TAWE", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rq1_scaling_analysis.png"), dpi=300)
    plt.close()


def plot_tawe_explosion_vs_walk_length(
    tawe_counts: Dict[int, int],
    graph_size: int,
    output_dir: str,
) -> None:
    """
    Plot the explosion of unique TAWs vs walk length for RQ1.
    """
    mc_sample_size = 1000
    walk_lengths   = [wl for wl in sorted(tawe_counts) if tawe_counts[wl] is not None]
    tawe_values    = [tawe_counts[wl] for wl in walk_lengths]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(walk_lengths, tawe_values, marker="o", linewidth=2, color="purple", label="Unique TAWs")
    ax.axhline(
        y=mc_sample_size, color="red", linestyle="--", linewidth=2,
        label=f"Fixed MC Sample (n = {mc_sample_size})",
    )
    ax.set_xlabel("Walk Length", fontsize=12)
    ax.set_ylabel("Number of Unique TAWs", fontsize=12)
    ax.set_title(
        f"TAW Explosion: Unique Walk Patterns vs Walk Length (Graph Size = {graph_size} Nodes)",
        fontsize=14,
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rq1_taw_explosion.png"), dpi=300)
    plt.close()



# RQ2 plots
def plot_vrf_and_variance(
    results: Dict[str, Dict[int, Dict[str, float]]],
    graph_type: str,
    output_dir: str,
    n_samples: int,
    node_roles: Optional[Dict[int, str]] = None,
) -> None:
    """
    Plot per-role variance and VRF for RQ2.
    """
    roles     = sorted(set(node_roles.values())) if node_roles else ["all"]
    # Determine baseline sampler name
    baseline = "naive_mc" if "naive_mc" in results else "naive_stratified"
    is_names  = [n for n in results if n != baseline]
    all_names = list(results.keys())

    fig, (ax_var, ax_vrf) = plt.subplots(1, 2, figsize=(20, 6))

    x     = np.arange(len(roles))
    width = 0.2

    # Plot VRF bars
    for i, name in enumerate(is_names):
        role_vrfs = [
            results[baseline][n_samples].get(f"variance_{r}", 1e-16)
            / max(results[name][n_samples].get(f"variance_{r}", 1e-16), 1e-16)
            for r in roles
        ]
        bars = ax_vrf.bar(
            x + i * width, role_vrfs, width,
            label=name, color=SAMPLER_STYLES.get(name, {"color": "gray"})["color"], alpha=0.8,
        )
        for bar, vrf in zip(bars, role_vrfs):
            ax_vrf.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{vrf:.2f}", ha="center", va="bottom", fontsize=8,
            )
    ax_vrf.set_yscale("log")

    ax_vrf.axhline(y=1.0, color="black", linestyle="--", linewidth=1.5, label="VRF = 1")
    ax_vrf.set_xticks(x + width * (len(is_names) - 1) / 2)
    ax_vrf.set_xticklabels(roles, fontsize=11)
    ax_vrf.set_ylabel("Variance Reduction Factor (Log Scale)", fontsize=12)
    ax_vrf.set_title(f"Per-Role VRF", fontsize=13)
    ax_vrf.grid(True, alpha=0.3, axis="y")
    ax_vrf.legend(loc="upper left")

    # Plot variance bars
    for i, name in enumerate(all_names):
        role_vars = [
            results[name][n_samples].get(f"variance_{r}", float("nan"))
            for r in roles
        ]
        bars = ax_var.bar(
            x + i * width, role_vars, width,
            label=name, color=SAMPLER_STYLES.get(name, {"color": "gray"})["color"], alpha=0.8,
        )

    ax_var.set_xticks(x + width * (len(all_names) - 1) / 2)
    ax_var.set_xticklabels(roles, fontsize=11)
    ax_var.set_yscale("log")
    ax_var.set_ylabel("Mean Estimator Variance (Log Scale)", fontsize=12)
    ax_var.set_title(f"Per-Role Variance", fontsize=13)
    ax_var.grid(True, alpha=0.3, axis="y")
    ax_var.legend(loc="upper left")

    plt.suptitle(f"{graph_type} | n_samples = {n_samples}", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"rq2_vrf_variance_{graph_type}.png"),
        dpi=300, bbox_inches="tight",
    )
    plt.close()


def plot_combined_vrf(
    all_results: Dict[str, Dict[str, Dict[int, Dict[str, float]]]],
    output_dir: str,
    max_samples: int,
) -> None:
    """
    Plot combined VRF summary across all graph types for RQ2.
    """
    graph_types = list(all_results.keys())

    fig, axes = plt.subplots(1, len(graph_types),
                             figsize=(6 * len(graph_types), 6), sharey=True)
    if len(graph_types) == 1:
        axes = [axes]

    for ax, graph_type in zip(axes, graph_types):
        results  = all_results[graph_type]
        baseline = "naive_mc" if "naive_mc" in results else "naive_stratified"
        is_names = [n for n in results if n != baseline]
        base_var = results[baseline][max_samples]["mean_variance"]
        vrfs = [
            base_var / max(results[name][max_samples]["mean_variance"], 1e-16)
            for name in is_names
        ]
        colors = [SAMPLER_STYLES.get(name, {"color": "gray"})["color"] for name in is_names]
        bars = ax.bar(is_names, vrfs, color=colors, alpha=0.85)
        ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1.5)
        ax.set_title(graph_type, fontsize=13)
        ax.set_xlabel("Sampler", fontsize=11)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, vrf in zip(bars, vrfs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{vrf:.2f}", ha="center", va="bottom", fontsize=8,
            )

    axes[0].set_ylabel("Variance Reduction Factor (Log Scale)", fontsize=12)
    axes[0].set_yscale("log")
    fig.suptitle(
        f"Variance Reduction Factors  (n_samples={max_samples})\n"
        "VRF > 1  →  method reduces variance (vs naive MC)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rq2_vrf_summary.png"), dpi=300)
    plt.close()

# RQ3 plots

def plot_downstream_results(results: dict, output_dir: str):
    """
    Plot downstream evaluation results for RQ3.

    """
    os.makedirs(output_dir, exist_ok=True)
    metrics = ["classification", "clustering", "fidelity"]
    metric_titles = {
        "classification": "Node Classification (Accuracy)",
        "clustering": "Node Clustering (ARI)",
        "fidelity": "Embedding Fidelity (Cosine Similarity)"
    }
    for metric in metrics:
        if metric not in results:
            continue
        plt.figure(figsize=(8, 6))
        for sampler, sampler_results in results[metric].items():
            n_samples = sorted(sampler_results.keys())
            means = [sampler_results[n][0] for n in n_samples]
            stds = [sampler_results[n][1] for n in n_samples]
            style = SAMPLER_STYLES.get(sampler, {"color": "gray", "marker": "o", "linestyle": "-"})
            plt.errorbar(
                n_samples, means, yerr=stds, label=sampler,
                color=style["color"], marker=style["marker"], linestyle=style["linestyle"], capsize=3
            )
        plt.xlabel("MC Sample Size", fontsize=12)
        plt.ylabel(metric_titles[metric], fontsize=12)
        plt.title(f"{metric_titles[metric]} vs. MC Sample Size", fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"rq3_{metric}.png"), dpi=300)
        plt.close()
    return


def plot_clustering_evaluation(results: Dict, output_dir: str, sample_sizes=None):
    """
    Plot clustering evaluation results (ARI, Silhouette, Cosine Similarity) for RQ3.
    """
    if sample_sizes is None:
        sample_sizes = sorted(list(results["naive_mc"].keys()))
    exact = results["exact"]
    colors = {"naive_mc": "steelblue", "control_variate": "darkorange"}
    labels = {"naive_mc": "Naive MC",  "control_variate": "Control Variate"}
    roles = sorted(results["naive_mc"][sample_sizes[0]]["cos_sim_role"].keys())
    xs = sample_sizes

    n_role_axes = min(3, len(roles))
    fig = plt.figure(figsize=(15, 10))
    gs = plt.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax_ari = fig.add_subplot(gs[0, 0])
    ax_sil = fig.add_subplot(gs[0, 1])
    ax_cos = fig.add_subplot(gs[0, 2])
    ax_roles = [fig.add_subplot(gs[1, i]) for i in range(n_role_axes)]

    for ax, (metric, ylabel, title, ceiling) in zip(
        [ax_ari, ax_sil, ax_cos],
        [
            ("ari",     "ARI",                    "Clustering ARI vs Ground Truth",       exact["ari"]),
            ("sil",     "Silhouette Score",        "Embedding Cluster Quality",            exact["sil"]),
            ("cos_sim", "Mean Cosine Similarity",  "Embedding Fidelity (Overall)",         1.0),
        ],
    ):
        for sampler, color in colors.items():
            means = np.array([results[sampler][n][metric][0] for n in xs])
            stds  = np.array([results[sampler][n][metric][1] for n in xs])
            ax.plot(xs, means, marker="o", color=color, label=labels[sampler])
            ax.fill_between(xs, means - stds, means + stds, alpha=0.2, color=color)
        ax.axhline(ceiling, linestyle="--", color="black", linewidth=1.2, label="Exact TAWE")
        ax.set_xscale("log")
        ax.set_xlabel("MC Sample Size")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)

    for ax, role in zip(ax_roles, roles[:n_role_axes]):
        for sampler, color in colors.items():
            means = np.array([results[sampler][n]["cos_sim_role"][role][0] for n in xs])
            stds  = np.array([results[sampler][n]["cos_sim_role"][role][1] for n in xs])
            ax.plot(xs, means, marker="o", color=color, label=labels[sampler])
            ax.fill_between(xs, means - stds, means + stds, alpha=0.2, color=color)
        ax.axhline(1.0, linestyle="--", color="black", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("MC Sample Size")
        ax.set_ylabel("Cosine Similarity")
        ax.set_title(f"Embedding Fidelity -- {role}")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        "RQ3: MC TAWE vs Exact TAWE -- Clustering Convergence (Barbell, clique=15, bridge=3)",
        fontsize=12,
    )
    path = os.path.join(output_dir, "rq3_clustering_convergence.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved to {path}")
    plt.close()


def plot_graph(graph, title, node_roles, color_legend, filename, output_dir, pos=None):
    """
    Visualize the graph with nodes colored by their roles and include a legend with mean degree per role.
    """
    plt.figure(figsize=(10, 8))
    if pos is None:
        pos = nx.spring_layout(graph, seed=42)
    colors = [color_legend.get(node_roles.get(n, None), 'gray') for n in graph.nodes()]
    nx.draw_networkx_nodes(graph, pos, node_size=40, node_color=colors)
    nx.draw_networkx_edges(graph, pos, alpha=0.3)
    plt.title(title)
    # Compute average degree per role
    degrees = dict(graph.degree())
    role_degrees = {}
    for n, role in node_roles.items():
        role_degrees.setdefault(role, []).append(degrees.get(n, 0))
    # Legend with mean degree
    handles = []
    for lab, col in color_legend.items():
        mean_deg = np.mean(role_degrees[lab]) if lab in role_degrees else 0
        label_str = f"{lab} (mean degree={mean_deg:.2f})"
        handles.append(plt.Line2D([0], [0], marker='o', color='w', label=label_str,
                                  markerfacecolor=col, markersize=10))
    plt.legend(handles=handles, loc='best')
    plt.axis('off')
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), dpi=300)
    plt.close()
    