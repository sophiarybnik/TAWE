import os
import sys
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_DIR = "results/rq2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

from utils.graphs import (
    build_synthetic_graph,
    barabasi_albert_node_roles,
    barbell_node_roles,
    hierarchical_node_roles
)
from utils.plots import plot_graph

from config import (
    DEFAULT_SEED, 
    BA_N, BA_M, CLIQUE_SIZE, BRIDGE_LEN, TREE_BRANCHING, TREE_DEPTH
)

# Barabasi-Albert Graph
ba_graph = build_synthetic_graph(
    "barabasi_albert",
    seed=DEFAULT_SEED,
    num_nodes=BA_N,
    barabasi_m=BA_M,
)

# Barbell Graph
barbell_graph = build_synthetic_graph(
    "barbell",
    seed=DEFAULT_SEED,
    barbell_clique_size=CLIQUE_SIZE,
    barbell_bridge_len=BRIDGE_LEN,
)

# Hierarchical Tree Graph
hierarchical_graph = build_synthetic_graph(
    "balanced_tree",
    seed=DEFAULT_SEED,
    tree_branching=TREE_BRANCHING,
    tree_depth=TREE_DEPTH,
)


if __name__ == "__main__":
    ba_roles = barabasi_albert_node_roles(ba_graph, hub_quantile=0.90, periphery_quantile=0.30)
    ba_palette = {"hub": "red", "connector": "gold", "periphery": "blue"}
    plot_graph(ba_graph, "Barabasi-Albert Graph (Role Coloring)", ba_roles, ba_palette, "barabasi_albert.png", pos=None, output_dir=OUTPUT_DIR)

    barbell_roles = barbell_node_roles(CLIQUE_SIZE, BRIDGE_LEN)
    barbell_palette = {"clique": "green", "anchor": "orange", "bridge": "purple"}
    plot_graph(barbell_graph, "Barbell Graph (Role Coloring)", barbell_roles, barbell_palette, "barbell.png", pos=None, output_dir=OUTPUT_DIR)

    hierarchical_roles = hierarchical_node_roles(hierarchical_graph)
    hierarchical_palette = {"root": "red", "internal": "gold", "leaf": "blue"}
    plot_graph(hierarchical_graph, "Hierarchical Tree Graph (Role Coloring)", hierarchical_roles, hierarchical_palette, "hierarchical.png", pos=None, output_dir=OUTPUT_DIR)
