"""
RQ2: Variance Reduction via Importance Sampling

Overview:

Naive MC samples walks according to the true distribution p, which is uniform over neighbours at each step.
This is simple and unbiased, but can have high variance if there are many walk patterns that are structurally 
important but rarely reached by a uniform random walk.

Importance Sampling (IS) addresses this by biasing the walk-sampling distribution q(x) away from the true 
distribution p(x), then correcting each sample with an importance weight w = p(x) / q(x).

Three biased proposal distributions are tested:
1. Degree-Biased (DB): At each step, prefer high-degree neighbours.
2. Inverse-Degree-Biased (IDB): At each step, prefer low-degree neighbours.
3. Node2Vec-Style (N2V): Uses the node2vec (p, q) second-order bias.

A Control Variate (CV) sampler is also implemented as a post-hoc variance reduction technique. It shrinks 
each node's MC estimate toward a role-level baseline, with shrinkage weight alpha set to R², the fraction of 
cross-node variance within a role explained by the baseline.

Idea: run each sampler multiple times on the same node (only on the held-out measure split to prevent leakage 
and enable fair comparison), observe how much the estimates spread across trials, average over walk patterns and 
nodes.
"""

from pathlib import Path
import sys
import os

# Set root to be able to import modules
PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = "results/rq2"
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
from typing import Dict, List, Optional
import time
import multiprocessing as mp
import networkx as nx
import numpy as np

# Custom modules
from tawe.core import (
    MonteCarloTAWE,
    DegreeBiasedTAWE,
    InvDegreeBiasedTAWE,
    Node2VecStyleTAWE,
    GraphCache,
    ControlVariateTAWE,
)

from utils.graphs import build_synthetic_graph, hierarchical_node_roles, barabasi_albert_node_roles, barbell_node_roles, robust_barbell_node_roles
from utils.plots import plot_vrf_and_variance, plot_combined_vrf

# Config parameters
from config import (
    DEFAULT_SEED,
    DEFAULT_MAX_WALK_LENGTH,
    SAMPLE_SIZE,
    N_EVAL_NODES,
    VARIANCE_TRIALS,
    BA_N, BA_M, BA_HUB_QUANTILE, BA_PERIPHERY_QUANTILE,
    CLIQUE_SIZE, BRIDGE_LEN,
    TREE_BRANCHING, TREE_DEPTH,
    ALPHA_MAX
)

def sample_eval_nodes(graph: nx.Graph, n: int, seed: int = DEFAULT_SEED) -> List[int]:
    """
    Return n nodes stratified by degree quantile.
    Ensures evaluation covers hub nodes, mid-degree, and leaf/bridge nodes
    rather than clustering in one structural role.
    """
    rng = np.random.default_rng(seed)
    nodes = list(graph.nodes())
    if len(nodes) <= n:
        return nodes

    degrees = np.array([graph.degree(v) for v in nodes])
    sorted_nodes = [nodes[i] for i in np.argsort(degrees)] # sort nodes by degree
    quantile_edges = np.linspace(0, len(nodes), n + 1, dtype=int) # n+1 edges define n quantile buckets
    selected = []
    for lo, hi in zip(quantile_edges, quantile_edges[1:]): # for each quantile bucket, sample one node uniformly at random
        bucket = sorted_nodes[lo:hi]
        selected.append(int(rng.choice(bucket)))
    return selected



def _build_samplers(graph: nx.Graph, cache: GraphCache) -> Dict[str, object]:
    """
    Build IS sampler instances sharing one GraphCache.
    ControlVariateTAWE is constructed and fitted separately in
    run_variance_comparison to enforce the fit/measure split.
    """
    wl = DEFAULT_MAX_WALK_LENGTH
    return {
        "naive_mc":       MonteCarloTAWE(graph, wl),
        "degree_biased":  DegreeBiasedTAWE(graph, wl, cache),
        "inv_degree":     InvDegreeBiasedTAWE(graph, wl, cache),
        "node2vec_style": Node2VecStyleTAWE(graph, wl, cache=cache),
    }


def _node_pattern_variance(
    sampler,
    node: int,
    n_samples: int,
    n_trials: int,
) -> float:
    """
    Run the sampler n_trials times independently on each node, producing n_trials
    different proportion dictionaries. For every walk pattern label that appeared in any
    trial, compute the variance of its estimated proportion across the trials. Average
    those per-pattern variances into a single number for that node.
    """
    trial_estimates: List[Dict[str, float]] = [
        sampler.compute_proportions(node, n_samples)
        for _ in range(n_trials)
    ] # list of dicts: each dict is a trial, mapping walk pattern label to estimated proportion for that pattern in that trial
    all_labels: set = set()
    for est in trial_estimates:
        all_labels.update(est.keys()) # set of all walk pattern labels that appeared in any trial for this node
    if not all_labels:
        return float("nan") # if no walks were sampled at all (e.g. isolated node), variance is undefined
    per_pattern = []
    for label in all_labels:
        estimates_k = np.array(
            [est.get(label, 0.0) for est in trial_estimates], dtype=float
        ) # for this pattern label, get the estimated proportion from each trial (0.0 if it didn't appear in that trial), as a numpy array
        per_pattern.append(float(np.var(estimates_k))) # compute the variance of this pattern's estimated proportion across trials, and add to the list
    return float(np.mean(per_pattern))


def measure_variance(
    sampler,
    nodes: List[int],
    n_samples: int,
    n_trials: int,
    node_roles: Optional[Dict[int, str]] = None,
) -> Dict[str, float]:
    """
    Returns:
        mean_variance          : overall mean variance across all nodes & patterns
        variance_<role>        : per-role mean variance for each role
        cost_per_sample_s      : seconds per individual walk sample
    """
    role_vars: Dict[str, List[float]] = defaultdict(list)
    all_vars: List[float] = []
    t_start = time.time()

    for node in nodes:
        v = _node_pattern_variance(sampler, node, n_samples, n_trials) # compute the average variance of walk pattern proportions across trials for this node
        if not np.isnan(v):
            all_vars.append(v) # add this node's variance to the overall list
            if node_roles is not None:
                role = node_roles.get(node, "other")
                role_vars[role].append(v) # add this node's variance to the list for its role

    elapsed = time.time() - t_start
    cost_per_sample = elapsed / max(n_trials * len(nodes) * n_samples, 1) # compute the cost per individual walk sample

    result: Dict[str, float] = {
        "mean_variance":     float(np.mean(all_vars)) if all_vars else float("nan"),
        "cost_per_sample_s": cost_per_sample,
    }
    for role, vals in role_vars.items():
        result[f"variance_{role}"] = float(np.mean(vals)) if vals else float("nan") # compute the mean variance for this role
    return result


def run_variance_comparison(
    graph: nx.Graph,
    graph_type: str,
    node_roles: Optional[Dict[int, str]] = None,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    Returns results[sampler_name][SAMPLE_SIZE] = metrics dict containing
    mean_variance, variance_<role> per role, and cost_per_sample_s.

    Control variate split:
        eval_nodes is shuffled and split 50/50.
        fit_nodes is used only to fit CV baselines and alphas.
        measure_nodes is used to measure variance for ALL samplers.
    """
    print("\n" + "=" * 70)
    print(f"RQ2: Variance Comparison: {graph_type}")
    print(f"     Nodes: {graph.number_of_nodes()}, Edges: {graph.number_of_edges()}")
    role_counts = {}
    for r in node_roles.values():
        role_counts[r] = role_counts.get(r, 0) + 1
    print(f"     Node roles: " + ", ".join(f"{r}={c}" for r, c in sorted(role_counts.items())))
    print(f"     Sample Size: {SAMPLE_SIZE}, Number of nodes evaluated: {N_EVAL_NODES}, Number of trials per node: {VARIANCE_TRIALS}")
    print("=" * 70)

    if node_roles:
        role_nodes = list(node_roles.keys())
        remaining = [n for n in graph.nodes() if n not in node_roles]
        extra = sample_eval_nodes(
            graph.subgraph(remaining) if remaining else graph,
            max(0, N_EVAL_NODES - len(role_nodes)),
        ) if remaining else []
        eval_nodes = list(set(role_nodes + extra))
    else:
        eval_nodes = sample_eval_nodes(graph, N_EVAL_NODES)

    # Shuffle deterministically and split 50/50 so CV baselines are never
    # estimated on the same nodes where variance is later measured.
    rng      = np.random.default_rng(DEFAULT_SEED)
    shuffled = rng.permutation(eval_nodes).tolist()
    mid      = len(shuffled) // 2
    fit_nodes     = shuffled[:mid]
    measure_nodes = shuffled[mid:]
    print(f"  CV split: {len(fit_nodes)} fit nodes, {len(measure_nodes)} measure nodes")

    cache        = GraphCache(graph)
    sampler_dict = _build_samplers(graph, cache)

    # Build and fit CV on the held-out fit split only
    cv_sampler = ControlVariateTAWE(graph, node_roles or {}, DEFAULT_MAX_WALK_LENGTH, ALPHA_MAX)
    cv_sampler.fit(fit_nodes, num_samples=SAMPLE_SIZE)
    sampler_dict["control_variate"] = cv_sampler

    results: Dict[str, Dict[int, Dict[str, float]]] = {name: {} for name in sampler_dict}

    for name, sampler in sampler_dict.items():
        # All samplers evaluated on measure_nodes only for fair comparison
        metrics = measure_variance(sampler, measure_nodes, SAMPLE_SIZE, VARIANCE_TRIALS, node_roles)
        results[name][SAMPLE_SIZE] = metrics

        naive_var = results["naive_mc"][SAMPLE_SIZE]["mean_variance"] if "naive_mc" in results and SAMPLE_SIZE in results["naive_mc"] else float("nan")
        vrf  = naive_var / max(metrics["mean_variance"], 1e-16) if not np.isnan(naive_var) and name != "naive_mc" else 1.0
        flag = " ✓" if (not np.isnan(vrf) and vrf > 1.0 and name != "naive_mc") else ""

        role_parts = "  |  " + "  ".join(
            f"{k.replace('variance_', '')}={v:.6f}"
            for k, v in sorted(metrics.items())
            if k.startswith("variance_")
        ) if node_roles else ""
        print(
            f"    {name}:\n    Var: {metrics['mean_variance']:.8f} | "
            f"VRF: {vrf:.4f} | Cost/sample: {metrics['cost_per_sample_s']*1e3:.4f} ms"
            + role_parts + flag
        )

    return results


def print_summary_table(
    all_results: Dict[str, Dict[str, Dict[int, Dict[str, float]]]],
) -> None:
    print("\n" + "=" * 70)
    print(f"RQ2 Summary  (n_samples = {SAMPLE_SIZE})")
    print("=" * 70)

    header = f"  {'Graph':<18} {'Sampler':<20} {'Variance':>14} {'VRF':>8} {'Cost(ms)':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for graph_type, results in all_results.items():
        naive_var = results["naive_mc"][SAMPLE_SIZE]["mean_variance"]
        for name in results:
            m   = results[name][SAMPLE_SIZE]
            vrf = naive_var / max(m["mean_variance"], 1e-16) if name != "naive_mc" else 1.0
            flag = " ✓" if vrf > 1.0 and name != "naive_mc" else ""
            print(
                f"  {graph_type:<18} {name:<20} "
                f"{m['mean_variance']:>14.8f} {vrf:>8.4f} "
                f"{m['cost_per_sample_s']*1e3:>10.4f}{flag}"
            )
        print()


def is_graph_sweep() -> Dict[str, Dict[str, Dict[int, Dict[str, float]]]]:
    all_results: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {}
    graph_configs = [
        (
            "barabasi_albert",
            lambda: build_synthetic_graph(
                "barabasi_albert",
                seed=DEFAULT_SEED,
                num_nodes=BA_N,
                barabasi_m=BA_M,
            ),
        ),
        (
            "barbell",
            lambda: build_synthetic_graph(
                "barbell",
                seed=DEFAULT_SEED,
                barbell_clique_size=CLIQUE_SIZE,
                barbell_bridge_len=BRIDGE_LEN,
            ),
        ),
        (
            "hierarchical",
            lambda: build_synthetic_graph(
                "balanced_tree",
                seed=DEFAULT_SEED,
                tree_branching=TREE_BRANCHING,
                tree_depth=TREE_DEPTH,
            ),
        ),
    ]

    role_factories = {
        "barabasi_albert": lambda g: barabasi_albert_node_roles(g, BA_HUB_QUANTILE, BA_PERIPHERY_QUANTILE),
        "barbell":         lambda g: robust_barbell_node_roles(g, CLIQUE_SIZE, BRIDGE_LEN),
        "hierarchical":    lambda g: hierarchical_node_roles(g),
    }

    for graph_type, graph_factory in graph_configs:
        graph      = graph_factory()
        node_roles = role_factories[graph_type](graph)

        results = run_variance_comparison(graph, graph_type, node_roles)
        all_results[graph_type] = results
        plot_vrf_and_variance(results, graph_type, OUTPUT_DIR, SAMPLE_SIZE, node_roles)

    return all_results


def main():
    print("\n" + "=" * 70)
    print("RQ2: Variance Reduction via Importance Sampling")
    print("=" * 70)

    results = is_graph_sweep()

    print_summary_table(results)
    plot_combined_vrf(results, OUTPUT_DIR, SAMPLE_SIZE)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()