"""
RQ1: Baseline Reproduction & Convergence Analysis

Overview:

TAWE builds a node embedding by looking at the distribution of random walks starting from that 
node. For each node, the "true" embedding is a probability distribution over walk patterns, e.g. 
"30% of walks look like pattern A, 20% look like pattern B", etc. 

Exact TAWE enumerates all possible walks explicitly, which becomes intractable as graph size and 
walk length grow. The Monte Carlo version tries to approximate that distribution by sampling. The 
key question RQ1 is asking is: how well does sampling approximate the exact distribution, and how 
many samples do you need?

"""
from pathlib import Path
import sys
import os

# Set root to be able to import modules
PROJECT_ROOT = Path.cwd().parent 
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = "results/rq1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Log the console output
log_path = os.path.join(OUTPUT_DIR, "run_log.txt")

class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
    def flush(self):
        for f in self.files:
            f.flush()

log_file = open(log_path, "w", encoding="utf-8")

sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)

# Standard imports
from collections import defaultdict
from typing import Dict, List, Tuple
import time
import multiprocessing as mp
import networkx as nx
import numpy as np

# Custom modules
from tawe.core import (
    TAWEExact,
    MonteCarloTAWE,
    compute_exact_embeddings,
    count_unique_tawes
)
from utils.process import run_with_timeout, TimeoutError
from utils.graphs import build_synthetic_graph
from utils.metrics import jensen_shannon_divergence
from utils.plots import plot_decomposition, plot_error_decay, plot_scaling_analysis, plot_tawe_explosion_vs_walk_length

# Config parameters
from config import (
    DEFAULT_GRAPH_SIZE,
    DEFAULT_SEED,
    DEFAULT_MAX_WALK_LENGTH,
    DEFAULT_EDGE_PROB,  
    DEFAULT_MAX_NEIGHBORHOOD_RADIUS,
    MC_SAMPLE_SIZES,
    TIMEOUT,
    N_TRIALS)


def compare_exact_vs_mc(exact_embeddings: Dict[int, Dict[str, float]], graph: nx.Graph) -> Dict[int, Dict[str, float]]:
    print("\n" + "=" * 70)
    print("Computing Divergence Between Exact and Monte Carlo TAWE Distributions:")
    print("=" * 70)

    nodes = list(graph.nodes())

    print(f"\nGraph type: erdos_renyi, nodes: {len(nodes)}, max walk length: {DEFAULT_MAX_WALK_LENGTH}, n_trials: {N_TRIALS}")
    print(f"Jensen-Shannon Divergence is averaged across all nodes and trials for different MC sample sizes:")

    results: Dict[int, Dict[str, float]] = {}

    for n_samples in MC_SAMPLE_SIZES:
        mc = MonteCarloTAWE(graph, max_walk_length=DEFAULT_MAX_WALK_LENGTH)
        node_js: Dict[int, List[float]] = defaultdict(list)

        for _ in range(N_TRIALS):
            for node in nodes:
                mc_probs = mc.compute_proportions(node, n_samples) # compute MC approximation for this node and sample size
                exact_probs = exact_embeddings[node] # get exact distribution for this node
                all_keys = sorted(set(exact_probs) | set(mc_probs)) # get all unique walk patterns that appear in either distribution
                true_vec = np.array([exact_probs.get(k, 0.0) for k in all_keys]) # convert exact distribution to vector aligned with all_keys
                mc_vec = np.array([mc_probs.get(k, 0.0) for k in all_keys]) # convert MC distribution to vector aligned with all_keys
                js = jensen_shannon_divergence(true_vec, mc_vec) # compute JS divergence between exact and MC distributions for this node and trial
                node_js[node].append(js) # accumulate JS divergences for this node across trials

        mean_js = np.mean([np.mean(js_list) for js_list in node_js.values()]) # average JS error across all nodes and trials
        results[n_samples] = {"mean_js": mean_js,}
        print(f"\n  n_samples={n_samples} | Mean JS: {mean_js:.6f}")
    return results


def compute_convergence_metrics(
    graph: nx.Graph,
    nodes: List[int],
    sample_sizes: List[int],
    n_trials: int,
    all_exact: Dict[int, Dict[str, float]],
) -> Tuple[Dict[str, Tuple[List[float], List[float]]], Dict[int, Tuple[List[float], List[float]]]]:
    """
    Compute bias and variance of Monte Carlo TAWE. Returns averaged metrics across all trials/nodes.
    """
    per_node_results: Dict[int, Tuple[List[float], List[float]]] = {}

    for node in nodes:
        true_proportions = all_exact[node]

        node_biases: List[float] = []
        node_variances: List[float] = []

        for n_samples in sample_sizes:
            mc = MonteCarloTAWE(graph, max_walk_length=DEFAULT_MAX_WALK_LENGTH) # create a new MC TAWE instance for this sample size (to reset any internal state)
            trial_proportions = [
                mc.compute_proportions(node, n_samples) for _ in range(n_trials)
            ] # compute MC approximations for this node, sample size, and all trials

            all_walks = set(true_proportions) # start with all walk patterns that appear in the true distribution
            for tp in trial_proportions:
                all_walks.update(tp.keys()) # add any walk patterns that appear in the MC approximations across trials (to ensure we consider all patterns that could contribute to bias/variance)

            walk_biases: List[float] = []
            walk_variances: List[float] = []
            for walk in all_walks:
                true_prob = true_proportions.get(walk, 0.0)
                estimates = np.array(
                    [tp.get(walk, 0.0) for tp in trial_proportions], dtype=float
                )
                walk_biases.append(abs(np.mean(estimates) - true_prob)) # compute bias for this walk pattern as absolute difference between true probability and average MC estimate across trials
                walk_variances.append(float(np.var(estimates))) #   compute variance for this walk pattern as variance of MC estimates across trials

            node_biases.append(float(np.mean(walk_biases)) if walk_biases else float("nan"))
            node_variances.append(float(np.mean(walk_variances)) if walk_variances else float("nan"))

        per_node_results[node] = (node_biases, node_variances)

    averaged_results: Dict[str, Tuple[List[float], List[float]]] = {}
    if per_node_results:
        all_biases = np.nanmean([b for b, _ in per_node_results.values()], axis=0)
        all_variances = np.nanmean([v for _, v in per_node_results.values()], axis=0)
        averaged_results["averaged"] = (all_biases.tolist(), all_variances.tolist())

    return averaged_results, per_node_results


def mse_analysis() -> Dict[str, Tuple[List[float], List[float]]]:
    graph_types = ["erdos_renyi", "barabasi_albert", "watts_strogatz"]
    results: Dict[str, Tuple[List[float], List[float]]] = {}

    print("\n" + "=" * 70)
    print("MSE Decomposition of Monte Carlo TAWE:")
    print("=" * 70)
    print(f"Bias and Variance of Monte Carlo TAWE, averaged across all nodes and trials for different MC sample sizes:")

    for graph_type in graph_types:
        graph = build_synthetic_graph(graph_type, seed=DEFAULT_SEED, num_nodes=DEFAULT_GRAPH_SIZE, edge_prob=DEFAULT_EDGE_PROB, barabasi_m=2, watts_k=4, watts_p=0.1)
        nodes = list(graph.nodes())
        print(f"\nGraph type: {graph_type}, nodes: {len(nodes)}, max walk length: {DEFAULT_MAX_WALK_LENGTH}, n_trials: {N_TRIALS}")


        try:
            all_exact = run_with_timeout(
                compute_exact_embeddings,
                graph,
                DEFAULT_MAX_WALK_LENGTH,
                2,
                timeout_seconds=TIMEOUT,
            )
        except TimeoutError:
            print(f"  [TIMEOUT] Exact TAWE timed out for graph {graph_type}. Skipping.")
            continue

        try:
            averaged_results, per_node_results = compute_convergence_metrics(
                graph, nodes, MC_SAMPLE_SIZES, N_TRIALS, all_exact
            )
        except RuntimeError as exc:
            print(str(exc))
            continue

        if "averaged" not in averaged_results:
            print("  No valid results — all nodes timed out or returned empty.")
            continue

        all_biases, all_variances = averaged_results["averaged"]
        results[graph_type] = (all_biases, all_variances)

        print("  Averaged across all nodes:")
        for n_samples, avg_bias, avg_variance in zip(MC_SAMPLE_SIZES, all_biases, all_variances):
            print(
                f"    Samples: {n_samples:5d} | "
                f"Bias: {avg_bias:.8f} | Variance: {avg_variance:.8f}"
            )

        print(f"\n  Individual node results (first 3 nodes):")
        for node in sorted(per_node_results.keys())[:3]:
            node_biases, node_variances = per_node_results[node]
            print(f"    Node {node}:")
            for n_samples, bias, variance in zip(MC_SAMPLE_SIZES, node_biases, node_variances):
                print(
                    f"      Samples: {n_samples:5d} | "
                    f"Bias: {bias:.8f} | Variance: {variance:.8f}"
                )

    plot_decomposition(results, MC_SAMPLE_SIZES, OUTPUT_DIR)
    return results


def scaling_analysis() -> Dict[Tuple[int, int], Dict[str, float]]:
    """Analyze runtime scaling of exact TAWE vs Monte Carlo approximation."""
    print("\n" + "=" * 70)
    print("Scaling Analysis: Exact vs Approximate TAWE Runtime")
    print("=" * 70)

    graph_sizes = [25, 50, 100]
    walk_lengths = [2, 3, 4]
    results: Dict[Tuple[int, int], Dict[str, float]] = {}

    for size in graph_sizes:
        graph = build_synthetic_graph("erdos_renyi", seed=DEFAULT_SEED, num_nodes=size, edge_prob=DEFAULT_EDGE_PROB)

        for walk_length in walk_lengths:
            try:
                start_time_exact = time.time()
                run_with_timeout(
                    compute_exact_embeddings,
                    graph,
                    walk_length,
                    2,
                    timeout_seconds=TIMEOUT,
                )
                runtime_exact = time.time() - start_time_exact
            except TimeoutError:
                runtime_exact = f"timeout at {TIMEOUT}"

            start_time_approx = time.time()
            tawe_approx = MonteCarloTAWE(graph, max_walk_length=walk_length)
            tawe_approx.compute_proportions(root_node=0, num_samples=1000)
            runtime_approx = time.time() - start_time_approx

            exact_str = (
                f"{runtime_exact:.4f}" if isinstance(runtime_exact, float) else runtime_exact
            )
            print(
                f"  Graph Size: {size:3d}, Walk Length: {walk_length} | "
                f"Exact: {exact_str}s, Approx: {runtime_approx:.4f}s"
            )
            results[(size, walk_length)] = {"exact": runtime_exact, "approx": runtime_approx}

    plot_scaling_analysis(results, OUTPUT_DIR, TIMEOUT)
    return results


def tawe_explosion_analysis(graph_size: int = DEFAULT_GRAPH_SIZE) -> Dict[int, int]:
    """Analyze how the number of unique TAWEs scales with walk length."""
    print("\n" + "=" * 70)
    print(
        f"TAWE Explosion Analysis: Unique Walk Patterns vs Walk Length "
        f"(Graph Size = {graph_size})"
    )
    print("=" * 70)

    graph = build_synthetic_graph("erdos_renyi", seed=DEFAULT_SEED, num_nodes=graph_size, edge_prob=DEFAULT_EDGE_PROB)

    walk_lengths = [1, 2, 3, 4, 5, 6, 7, 8] 
    tawe_counts: Dict[int, int] = {}

    for walk_length in walk_lengths:
        try:
            print(f"  Counting TAWEs for walk length {walk_length}...")
            count = count_unique_tawes(graph, walk_length)
            tawe_counts[walk_length] = count
            print(f"    Walk Length {walk_length}: {count} unique TAWEs")
        except Exception as e:
            print(f"    Walk Length {walk_length}: Error - {e}")
            tawe_counts[walk_length] = None

    plot_tawe_explosion_vs_walk_length(tawe_counts, graph_size, OUTPUT_DIR)
    return tawe_counts


def main():
    print("\n" + "=" * 70)
    print("RQ1: Monte Carlo vs Exact TAWE")
    print("=" * 70)
    # 1. Compare exact vs MC (JS divergence, averaged across nodes and trials)
    graph_type = "erdos_renyi"
    graph = build_synthetic_graph(graph_type, seed=DEFAULT_SEED, num_nodes=DEFAULT_GRAPH_SIZE, edge_prob=DEFAULT_EDGE_PROB)

    nodes = list(graph.nodes())

    try:
        exact = TAWEExact(graph, max_walk_length=DEFAULT_MAX_WALK_LENGTH, max_neighborhood_radius=DEFAULT_MAX_NEIGHBORHOOD_RADIUS)
        exact_embeddings = {node: exact.compute_proportions(node) for node in nodes}
        results = compare_exact_vs_mc(exact_embeddings, graph)
    except TimeoutError:
        print(f"Exact TAWE timed out after {TIMEOUT} seconds. Skipping exact comparison.")
        results = {}

    # 2. MSE decomposition analysis on multiple graph types (bias & variance, averaged across nodes)
    convergence_results = mse_analysis()

    # 3. Convergence analysis: plot JS divergence decay as we increase MC samples, averaged across nodes
    plot_error_decay(results, graph_type, DEFAULT_GRAPH_SIZE, OUTPUT_DIR)

    # 4. Runtime scaling analysis for exact TAWE vs Monte Carlo approximation as we increase graph size and walk length
    scaling_results = scaling_analysis()

    # 5. TAWE explosion analysis - count how many unique TAWEs there are as we increase walk length
    tawe_results = tawe_explosion_analysis()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()