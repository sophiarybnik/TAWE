"""
RQ3: Downstream Task Evaluation

Overview:

Does approximation quality translate to downstream task quality?

Metrics:
    1. Adjusted Rand Index (ARI): measures agreement between k-means cluster
       assignments and ground-truth structural roles, corrected for chance.
       ARI=1.0 is perfect agreement, ARI=0.0 is no better than random.

    2. Silhouette Score: measures cluster compactness and inter-cluster separation
       in the embedding space.

    3. Mean cosine similarity (overall and per role): direct embedding fidelity
       measure between exact and MC embeddings for the same node.

Samplers compared:
    - naive_mc:        standard MC TAWE (baseline)
    - control_variate: CV-corrected MC TAWE from RQ2

"""

from pathlib import Path
import sys
import os

# Set root to be able to import modules
PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = "results/rq3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Log the console output
log_path = os.path.join(OUTPUT_DIR, "run_log.txt")

# Limit to single thread
os.environ["OMP_NUM_THREADS"] = "1"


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
import multiprocessing as mp
from collections import defaultdict
from typing import Dict, List, Tuple
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Custom modules
from tawe.core import (
    MonteCarloTAWE,
    ControlVariateTAWE,
    compute_exact_embeddings,
)
from utils.graphs import build_synthetic_graph, robust_barbell_node_roles
from utils.embeddings import build_vocab, to_matrix, per_node_cosine_similarity
from utils.plots import plot_clustering_evaluation, plot_graph

# Config parameters
from config import DEFAULT_SEED, DEFAULT_MAX_WALK_LENGTH, DEFAULT_MAX_NEIGHBORHOOD_RADIUS, MC_SAMPLE_SIZES, N_TRIALS, SMALL_CLIQUE_SIZE, SMALL_BRIDGE_LEN, CV_FIT_FRACTION, KMEANS_N_CLUSTERS, KMEANS_INIT, KMEANS_MAX_ITER



def run_clustering(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Returns:
        ari        -- Adjusted Rand Index vs ground-truth roles
        silhouette -- silhouette score of the k-means solution

    K-means is run with KMEANS_INIT random initialisations and the best
    solution (lowest inertia) is kept (this matters here because the role 
    clusters can be largely different in size, which causes random initialisation 
    to frequently produce degenerate solutions where a large cluster is split and 
    small classes are merged.

    """
    km = KMeans(
        n_clusters=KMEANS_N_CLUSTERS,
        n_init=KMEANS_INIT,
        max_iter=KMEANS_MAX_ITER,
        random_state=DEFAULT_SEED,
    )
    labels = km.fit_predict(X)
    ari = float(adjusted_rand_score(y, labels))
    sil = float(silhouette_score(X, labels)) if len(set(labels)) >= 2 else float("nan") # silhouette is undefined for 1 cluster, so return NaN in that case
    return ari, sil


def run_evaluation(
    graph: nx.Graph,
    node_roles: Dict[int, str],
    exact_embeddings: Dict[int, Dict[str, float]],
) -> Dict:
    """
    For each MC sample size, run N_TRIALS independent approximations and
    evaluate clustering and embedding fidelity against exact TAWE.
    """
    nodes       = list(graph.nodes())
    node_roles = {n: node_roles.get(n, "unknown") for n in graph.nodes()}
    roles       = sorted(set(node_roles.values()))
    role_to_int = {r: i for i, r in enumerate(roles)} # mapping from role name to integer label for clustering evaluation
    y           = np.array([role_to_int[node_roles[n]] for n in nodes]) # ground-truth role labels as integers for clustering evaluation

    # row indices per role, for per-role cosine similarity breakdown
    role_indices: Dict[str, List[int]] = defaultdict(list)
    for row, node in enumerate(nodes):
        role_indices[node_roles[node]].append(row)

    # exact baseline
    exact_vocab      = build_vocab(exact_embeddings)
    X_exact          = to_matrix(exact_embeddings, exact_vocab, nodes)
    exact_ari, exact_sil = run_clustering(X_exact, y)

    print(f"  Exact TAWE ceiling: ARI={exact_ari:.4f} | Silhouette={exact_sil:.4f}")
    print(f"  Vocab size: {len(exact_vocab)} patterns")

    results = {
        "exact":           {"ari": exact_ari, "sil": exact_sil},
        "naive_mc":        {},
        "control_variate": {},
    }

    # CV fit split: matches RQ2 methodology to prevent leakage
    rng       = np.random.default_rng(DEFAULT_SEED)
    shuffled  = rng.permutation(nodes).tolist()
    fit_nodes = shuffled[: int(len(shuffled) * CV_FIT_FRACTION)] # subset of nodes for fitting to prevent leakage at test time

    # sample size sweep
    for n_samples in MC_SAMPLE_SIZES:
        print(f"\n  n_samples = {n_samples}")

        mc_aris, mc_sils, mc_cos = [], [], []
        cv_aris, cv_sils, cv_cos = [], [], []
        mc_cos_role: Dict[str, List[float]] = defaultdict(list)
        cv_cos_role: Dict[str, List[float]] = defaultdict(list)

        for _ in range(N_TRIALS):
            # Naive MC
            mc_sampler    = MonteCarloTAWE(graph, DEFAULT_MAX_WALK_LENGTH)
            mc_embeddings = {n: mc_sampler.compute_proportions(n, n_samples) for n in nodes}

            vocab = build_vocab(exact_embeddings, mc_embeddings) # build joint vocab to ensure Xe and Xmc are aligned for fair cosine similarity evaluation
            Xe    = to_matrix(exact_embeddings, vocab, nodes) # exact embedding matrix (rows aligned with nodes list, columns aligned with joint vocab)
            Xmc   = to_matrix(mc_embeddings,    vocab, nodes) # MC embedding matrix (rows aligned with nodes list, columns aligned with joint vocab)

            cos = per_node_cosine_similarity(Xe, Xmc) # cosine similarity between exact and MC embedding for each node (row in Xe/Xmc)
            mc_cos.append(float(np.mean(cos)))
            for role, idxs in role_indices.items():
                mc_cos_role[role].append(float(np.mean(cos[idxs]))) # average cosine similarity for nodes of this role

            ari, sil = run_clustering(Xmc, y) # evaluate clustering performance of MC TAWE vs ground-truth roles
            mc_aris.append(ari)
            mc_sils.append(sil)

            # same process applied to control variate sampler
            cv_sampler = ControlVariateTAWE(graph, node_roles, DEFAULT_MAX_WALK_LENGTH)
            cv_sampler.fit(fit_nodes, num_samples=n_samples)
            cv_embeddings = {n: cv_sampler.compute_proportions(n, n_samples) for n in nodes}

            vocab_cv = build_vocab(exact_embeddings, cv_embeddings)
            Xe_cv    = to_matrix(exact_embeddings, vocab_cv, nodes)
            Xcv      = to_matrix(cv_embeddings,    vocab_cv, nodes)

            cos_cv = per_node_cosine_similarity(Xe_cv, Xcv)
            cv_cos.append(float(np.mean(cos_cv)))
            for role, idxs in role_indices.items():
                cv_cos_role[role].append(float(np.mean(cos_cv[idxs])))

            ari_cv, sil_cv = run_clustering(Xcv, y)
            cv_aris.append(ari_cv)
            cv_sils.append(sil_cv)

        def s(vals):
            return float(np.mean(vals)), float(np.std(vals))

        results["naive_mc"][n_samples] = {
            "ari":          s(mc_aris),
            "sil":          s(mc_sils),
            "cos_sim":      s(mc_cos),
            "cos_sim_role": {r: s(mc_cos_role[r]) for r in roles},
        }
        results["control_variate"][n_samples] = {
            "ari":          s(cv_aris),
            "sil":          s(cv_sils),
            "cos_sim":      s(cv_cos),
            "cos_sim_role": {r: s(cv_cos_role[r]) for r in roles},
        }

        mc = results["naive_mc"][n_samples]
        cv = results["control_variate"][n_samples]
        print(
            f"    naive_mc  | ARI: {mc['ari'][0]:.4f}+-{mc['ari'][1]:.4f} "
            f"| Sil: {mc['sil'][0]:.4f}+-{mc['sil'][1]:.4f} "
            f"| CosSim: {mc['cos_sim'][0]:.4f}+-{mc['cos_sim'][1]:.4f}"
        )
        print(
            f"    ctrl_var  | ARI: {cv['ari'][0]:.4f}+-{cv['ari'][1]:.4f} "
            f"| Sil: {cv['sil'][0]:.4f}+-{cv['sil'][1]:.4f} "
            f"| CosSim: {cv['cos_sim'][0]:.4f}+-{cv['cos_sim'][1]:.4f}"
        )
        print(f"    Per-role cosine similarity:")
        for role in roles:
            mc_r = mc["cos_sim_role"][role]
            cv_r = cv["cos_sim_role"][role]
            print(f"      {role:<12} naive={mc_r[0]:.4f}+-{mc_r[1]:.4f}  cv={cv_r[0]:.4f}+-{cv_r[1]:.4f}")

    return results


def print_summary(results: Dict) -> None:
    print("\n" + "=" * 90)
    print("RQ3 Summary -- Barbell Clustering Evaluation")
    print("=" * 90)
    exact = results["exact"]
    print(f"  Exact TAWE ceiling: ARI={exact['ari']:.4f} | Silhouette={exact['sil']:.4f}")
    print()

    header = f"  {'Sampler':<18} {'n_samples':>10} {'ARI':>18} {'Silhouette':>18} {'CosSim':>18}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for sampler in ["naive_mc", "control_variate"]:
        for n in MC_SAMPLE_SIZES:
            r = results[sampler][n]
            print(
                f"  {sampler:<18} {n:>10}"
                f"  {r['ari'][0]:.4f}+-{r['ari'][1]:.4f}"
                f"  {r['sil'][0]:.4f}+-{r['sil'][1]:.4f}"
                f"  {r['cos_sim'][0]:.4f}+-{r['cos_sim'][1]:.4f}"
            )
        print()

    roles = sorted(results["naive_mc"][MC_SAMPLE_SIZES[0]]["cos_sim_role"].keys())
    print("  Per-role cosine similarity at n=50 vs n=1000:")
    print(f"  {'Role':<14} {'naive n=50':>16} {'naive n=1000':>16} {'CV n=50':>16} {'CV n=1000':>16}")
    print("  " + "-" * 80)
    for role in roles:
        mc_s = results["naive_mc"][MC_SAMPLE_SIZES[0]]["cos_sim_role"][role]
        mc_l = results["naive_mc"][MC_SAMPLE_SIZES[-1]]["cos_sim_role"][role]
        cv_s = results["control_variate"][MC_SAMPLE_SIZES[0]]["cos_sim_role"][role]
        cv_l = results["control_variate"][MC_SAMPLE_SIZES[-1]]["cos_sim_role"][role]
        print(
            f"  {role:<14}"
            f"  {mc_s[0]:.4f}+-{mc_s[1]:.4f}"
            f"  {mc_l[0]:.4f}+-{mc_l[1]:.4f}"
            f"  {cv_s[0]:.4f}+-{cv_s[1]:.4f}"
            f"  {cv_l[0]:.4f}+-{cv_l[1]:.4f}"
        )



def main():
    print("\n" + "=" * 70)
    print("RQ3: Downstream Task Evaluation of MC TAWE vs Exact TAWE")
    print("=" * 70)
    print(f"Graph:        Barbell (clique_size={SMALL_CLIQUE_SIZE}, bridge_len={SMALL_BRIDGE_LEN})")
    print(f"Sample sizes: {MC_SAMPLE_SIZES}")
    print(f"Trials:       {N_TRIALS} per sample size")
    print(f"Tasks:        Node clustering (k-means k=3, ARI + silhouette)")
    print(f"              Embedding fidelity (cosine similarity, overall + per role)")
    print("=" * 70)

    graph      = build_synthetic_graph(
        "barbell",
        seed=DEFAULT_SEED,
        barbell_clique_size=SMALL_CLIQUE_SIZE,
        barbell_bridge_len=SMALL_BRIDGE_LEN,
    )
    node_roles = robust_barbell_node_roles(graph, SMALL_CLIQUE_SIZE, SMALL_BRIDGE_LEN)

    role_counts: Dict[str, int] = {}
    for r in node_roles.values():
        role_counts[r] = role_counts.get(r, 0) + 1 # count nodes per role for summary statistics
    print(f"\nGraph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print("Roles: " + ", ".join(f"{r}={c}" for r, c in sorted(role_counts.items())))

    color_legend = {
        'clique': 'steelblue',
        'anchor': 'darkorange',
        'bridge': 'green',
        'unknown': 'gray',
    }
    # Save plot of graph
    plot_graph(
        graph,
        title=f"Barbell (clique={SMALL_CLIQUE_SIZE}, bridge={SMALL_BRIDGE_LEN})",
        node_roles=node_roles,
        color_legend=color_legend,
        filename="barbell_graph.png",
        output_dir=OUTPUT_DIR
    )

    print("\nComputing exact TAWE embeddings (one-time reference)...")
    exact_embeddings = compute_exact_embeddings(
        graph,
        max_walk_length=DEFAULT_MAX_WALK_LENGTH,
        max_neighborhood_radius=DEFAULT_MAX_NEIGHBORHOOD_RADIUS,
    )
    print(f"  Vocab size: {len(build_vocab(exact_embeddings))} patterns")

    results = run_evaluation(graph, node_roles, exact_embeddings)
    print_summary(results)

    # Multi-metric clustering evaluation plot
    plot_clustering_evaluation(results, OUTPUT_DIR)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()