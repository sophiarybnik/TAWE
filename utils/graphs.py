import networkx as nx
from typing import Dict
import numpy as np

def build_synthetic_graph(
    graph_type: str = "erdos_renyi",
    num_nodes: int = 100,
    edge_prob: float = 0.1,
    seed: int = 42,
    barabasi_m: int = 2,
    watts_k: int = 4,
    watts_p: float = 0.1,
    barbell_clique_size: int = 3,
    barbell_bridge_len: int = 1,
    tree_branching: int = 2,
    tree_depth: int = 2,
) -> nx.Graph:
    if graph_type == "erdos_renyi":
        return nx.erdos_renyi_graph(num_nodes, edge_prob, seed=seed)
    if graph_type == "barabasi_albert":
        return nx.barabasi_albert_graph(num_nodes, barabasi_m, seed=seed)
    if graph_type == "watts_strogatz":
        return nx.watts_strogatz_graph(num_nodes, watts_k, watts_p, seed=seed)
    if graph_type == "barbell":
        return nx.barbell_graph(barbell_clique_size, barbell_bridge_len)
    if graph_type == "balanced_tree":
        return nx.balanced_tree(tree_branching, tree_depth)
    raise ValueError(f"Unsupported graph type: {graph_type}")


def barbell_node_roles(clique_size: int, bridge_len: int) -> Dict[int, str]:
    """
    Assign structural roles to barbell nodes.
      clique  : interior clique nodes
      anchor  : clique nodes directly connected to the bridge
      bridge  : internal bridge path nodes
    The two anchors are left[-1] and right[0] in build_barbell_graph.
    """
    left   = list(range(clique_size))
    bridge = list(range(clique_size, clique_size + bridge_len - 1))
    right  = list(range(clique_size + bridge_len - 1, 2 * clique_size + bridge_len - 1))

    roles: Dict[int, str] = {}
    for n in left:
        roles[n] = "anchor" if n == left[-1] else "clique"
    for n in bridge:
        roles[n] = "bridge"
    for n in right:
        roles[n] = "anchor" if n == right[0] else "clique"
    return roles


def robust_barbell_node_roles(graph: nx.Graph, clique_size: int, bridge_len: int) -> Dict[int, str]:
    """
    Assign structural roles to all nodes in a networkx barbell graph.
    This version matches the actual node indices from networkx.barbell_graph.
    """
    n_left = clique_size
    n_bridge = bridge_len
    n_right = clique_size
    roles = {}
    # Left clique: nodes 0 to n_left-1
    for n in range(n_left):
        roles[n] = "anchor" if n == n_left - 1 else "clique"
    # Bridge: nodes n_left to n_left + n_bridge - 1
    for n in range(n_left, n_left + n_bridge):
        roles[n] = "bridge"
    # Right clique: nodes n_left + n_bridge to n_left + n_bridge + n_right - 1
    for i, n in enumerate(range(n_left + n_bridge, n_left + n_bridge + n_right)):
        roles[n] = "anchor" if i == 0 else "clique"
    # Assign 'unknown' to any node not covered above
    for n in graph.nodes():
        if n not in roles:
            roles[n] = "unknown"
    return roles


def hierarchical_node_roles(graph: nx.Graph) -> Dict[int, str]:
    """
    Assign structural roles to balanced tree nodes by depth level.
      root     : depth 0
      internal : depth 1..depth-1
      leaf     : depth = max_depth
    Uses BFS from node 0 (the root in nx.balanced_tree).
    """
    roles: Dict[int, str] = {}
    depths = nx.single_source_shortest_path_length(graph, 0)
    max_depth = max(depths.values())
    for node, depth in depths.items():
        if depth == 0:
            roles[node] = "root"
        elif depth == max_depth:
            roles[node] = "leaf"
        else:
            roles[node] = "internal"
    return roles


def barabasi_albert_node_roles(
    graph: nx.Graph,
    hub_quantile: float,
    periphery_quantile: float,
) -> Dict[int, str]:
    """
    Label BA nodes by degree quantile:
      hub        : top (1 - hub_quantile) fraction by degree
      periphery  : bottom periphery_quantile fraction by degree
      connector  : everything in between
    """
    nodes = list(graph.nodes())
    degrees = np.array([graph.degree(n) for n in nodes], dtype=float)
    hub_thresh       = np.quantile(degrees, hub_quantile)
    periphery_thresh = np.quantile(degrees, periphery_quantile)
    roles: Dict[int, str] = {}
    for node, deg in zip(nodes, degrees):
        if deg >= hub_thresh:
            roles[node] = "hub"
        elif deg <= periphery_thresh:
            roles[node] = "periphery"
        else:
            roles[node] = "connector"
    return roles
