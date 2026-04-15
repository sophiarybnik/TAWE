"""
Core TAWE implementation for exact walk enumeration (Yan et al., 2024) and approximate methods.
"""

# Standard library imports
import networkx as nx
from collections import defaultdict, Counter
from typing import Dict, List
import numpy as np


def canonical_walk_label(walk: List[int], root_node: int = None,
                          graph: nx.Graph = None, hop_distances: dict = None) -> str:
    """
    Convert a walk to its Topological Anonymous Walk (TAW) representation.

    Each step is encoded as (anonymous_position, hop_from_root).

    If hop_distances is provided, use it; otherwise, compute it.
    """
    mapping = {}
    next_label = 0
    labeled_walk = []
    if hop_distances is None:
        hop_distances = nx.single_source_shortest_path_length(graph, root_node)
    for node in walk:
        if node not in mapping:
            mapping[node] = next_label
            next_label += 1 # assign the next available anonymous label to this node
        anon_pos = mapping[node] 
        hop = hop_distances.get(node, -1)
        labeled_walk.append(f"({anon_pos},{hop})") # encode the step as (anonymous_position, hop_from_root) and add it to the labeled walk
    return "-".join(labeled_walk)



class GraphCache:
    """
    Utility class to cache neighbor lists and proposal distributions for all nodes.
        - neighbors[v]: list of neighbors of v
        - degree[v]: degree of v
        - nbr_set[v]: set of neighbors of v (for O(1) membership checks)
        - uniform_p[v]: uniform distribution over neighbors of v
        - db_p[v]: degree-biased distribution over neighbors of v
        - idb_p[v]: inverse-degree-biased distribution over neighbors of v
    This allows all IS samplers to efficiently access proposal distributions without redundant computation.
    """
    def __init__(self, graph: nx.Graph):
        self.graph     = graph
        self.neighbors: Dict[int, List[int]]   = {}
        self.degree:    Dict[int, int]         = {}
        self.nbr_set:   Dict[int, set]         = {}
        self.uniform_p: Dict[int, np.ndarray]  = {}
        self.db_p:      Dict[int, np.ndarray]  = {}
        self.idb_p:     Dict[int, np.ndarray]  = {}

        for v in graph.nodes(): # precompute neighbors and degrees for all nodes
            nbrs = list(graph.neighbors(v))
            self.neighbors[v] = nbrs
            self.degree[v]    = len(nbrs)
            self.nbr_set[v]   = set(nbrs)

        for v, nbrs in self.neighbors.items(): # precompute proposal distributions for all nodes
            d = self.degree[v]
            if d == 0:
                empty = np.array([], dtype=float)
                self.uniform_p[v] = self.db_p[v] = self.idb_p[v] = empty # for isolated nodes, set empty arrays for proposal distributions
                continue
            self.uniform_p[v] = np.full(d, 1.0 / d, dtype=float) # uniform distribution over neighbors
            degs = np.array([self.degree[u] for u in nbrs], dtype=float) # degrees of neighbors for degree-biased distribution
            s    = degs.sum() # normalization constant for degree-biased distribution
            self.db_p[v] = degs / s if s > 0 else np.full(d, 1.0 / d) # degree-biased distribution (fallback to uniform if all neighbors have degree 0)
            inv           = 1.0 / np.maximum(degs, 1.0) # inverse degrees for inverse-degree-biased distribution (avoid division by zero)
            self.idb_p[v] = inv / inv.sum() # normalize to get inverse-degree-biased distribution


class BaseTAWE:
    def __init__(self, graph: nx.Graph, max_walk_length: int):
        self.graph = graph
        self.max_walk_length = max_walk_length

    def compute_proportions(self, root_node: int, num_samples: int = 1000) -> Dict[str, float]:
        raise NotImplementedError # to be implemented by subclasses


class TAWEExact(BaseTAWE):
    """
    Exact TAWE computation via BFS enumeration of all walks.
    """
    def __init__(self, graph: nx.Graph, max_walk_length: int, max_neighborhood_radius: int):
        super().__init__(graph, max_walk_length)
        self.max_neighborhood_radius = max_neighborhood_radius

    def get_neighborhood(self, root_node: int, radius: int) -> nx.Graph:
        # BFS to get all nodes within 'radius' hops of root_node, then return the induced subgraph
        nodes = {root_node}
        current_frontier = {root_node}
        for _ in range(radius):
            next_frontier = set()
            for node in current_frontier:
                next_frontier.update(self.graph.neighbors(node))
            current_frontier = next_frontier - nodes
            nodes.update(current_frontier)
        return self.graph.subgraph(nodes).copy()

    def enumerate_all_walks(self, neighborhood: nx.Graph, root_node: int, max_length: int) -> List[List[int]]:
        # BFS-like enumeration of all walks starting from root_node up to max_length
        completed_walks = []
        frontier = [[root_node]]
        for _ in range(max_length):
            next_frontier = []
            for walk in frontier:
                current_node = walk[-1]
                for neighbor in neighborhood.neighbors(current_node):
                    next_frontier.append(walk + [neighbor])
            completed_walks.extend(next_frontier)
            frontier = next_frontier
        return completed_walks

    def compute_proportions(self, root_node: int, num_samples: int = None) -> Dict[str, float]:
        # Enumerate all walks, compute their probabilities under uniform random walk, and count frequencies of canonical labels to get exact proportions.
        neighborhood = self.get_neighborhood(root_node, self.max_neighborhood_radius)
        hop_distances = nx.single_source_shortest_path_length(neighborhood, root_node)
        all_walks = self.enumerate_all_walks(neighborhood, root_node, self.max_walk_length)
        frequency_counter = defaultdict(float)
        for walk in all_walks:
            prob = 1.0
            for i in range(len(walk) - 1):
                node_degree = neighborhood.degree(walk[i])
                if node_degree == 0:
                    prob = 0.0
                    break
                prob *= 1.0 / node_degree
            if prob > 0:
                label = canonical_walk_label(walk, root_node=root_node, graph=neighborhood, hop_distances=hop_distances)
                frequency_counter[label] += prob
        total = sum(frequency_counter.values())
        return {k: v / total for k, v in frequency_counter.items()} if total else {}

    def compute_embeddings(self) -> Dict[int, Dict[str, float]]:
        # Compute exact TAWE embeddings for all nodes in the graph by calling compute_proportions for each node.
        return {node: self.compute_proportions(node) for node in self.graph.nodes()}


class MonteCarloTAWE(BaseTAWE):
    """Approximate TAWE distributions by sampling random walks. Naive Monte Carlo estimator where we first 
    estimate the length distribution of walks from the root node, then sample walk lengths according to this 
    distribution, and finally generate walks by simulating random walks of the sampled lengths. The proportions 
    are estimated by counting the canonical labels of the sampled walks.
    """
    def __init__(self, graph: nx.Graph, max_walk_length: int = 5):
        super().__init__(graph, max_walk_length)
        self._length_prob_cache = {}

    def _estimate_length_probabilities(self, root_node: int) -> Dict[int, float]:
        # Estimate the probability distribution over walk lengths by simulating a breadth-first expansion of 
        # random walks from the root node. 
        frontier = defaultdict(float)
        frontier[root_node] = 1.0
        length_probs: Dict[int, float] = {}
        for length in range(1, self.max_walk_length + 1):
            next_frontier = defaultdict(float)
            for node, prob in frontier.items():
                degree = self.graph.degree(node)
                if degree == 0:
                    continue
                for neighbor in self.graph.neighbors(node):
                    next_frontier[neighbor] += prob / degree
            length_probs[length] = sum(next_frontier.values())
            frontier = next_frontier
        return length_probs

    def random_walk(self, start_node: int, length: int) -> List[int]:
        # Simulate a random walk of the given length starting from start_node. Each step is chosen uniformly 
        # at random from the neighbors of the current node.
        walk = [start_node]
        current = start_node
        for _ in range(length):
            neighbors = list(self.graph.neighbors(current))
            if not neighbors:
                break
            current = np.random.choice(neighbors)
            walk.append(current)
        return walk

    def compute_proportions(self, root_node: int, num_samples: int = 1000) -> Dict[str, float]:
        # Compute approximate TAWE proportions by sampling random walks. The length of each walk is sampled 
        # according to the estimated length probabilities, and the walk itself is generated by a random walk. 
        if root_node not in self._length_prob_cache:
            self._length_prob_cache[root_node] = self._estimate_length_probabilities(root_node)
        length_probs = self._length_prob_cache[root_node]
        lengths = list(length_probs.keys())
        weights = np.array([length_probs[length] for length in lengths], dtype=float)
        if weights.sum() == 0:
            return {}
        weights /= weights.sum()
        counts = Counter()
        for _ in range(num_samples):
            length = int(np.random.choice(lengths, p=weights))
            walk = self.random_walk(root_node, length)
            if len(walk) == length + 1:
                counts[canonical_walk_label(walk, root_node=root_node, graph=self.graph)] += 1 # count the canonical label of this walk
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()} if total else {}


class ImportanceSampledTAWE(BaseTAWE):
    """
Base class for importance-sampled TAWE estimators. Subclasses implement different proposal distributions 
by overriding the _proposal_arrays method, which returns the candidate next nodes and their corresponding proposal 
probabilities given the current walk. The compute_proportions method samples walks according to the proposal 
distribution, computes importance weights, and estimates the TAWE proportions using a weighted count of canonical 
labels.
    """
    def __init__(self, graph: nx.Graph, max_walk_length: int = 5, cache: GraphCache = None):
        super().__init__(graph, max_walk_length)
        self._naive_mc = MonteCarloTAWE(graph, max_walk_length)
        self._cache = cache if cache is not None else GraphCache(graph)

    def _proposal_arrays(self, walk: List[int]):
        curr = walk[-1] # get the current node and return the candidate next nodes and their proposal probabilities
        return self._cache.neighbors[curr], self._cache.uniform_p[curr]

    def _sample_walk_with_weight(self, start_node: int, length: int):
        walk = [start_node]
        log_weight = 0.0
        for _ in range(length):
            candidates, q_probs = self._proposal_arrays(walk) # get candidate next nodes and proposal probabilities from the subclass's implementation of _proposal_arrays
            if len(candidates) == 0: # dead-end, no neighbors to walk to
                break
            idx = int(np.random.choice(len(candidates), p=q_probs))
            next_node = candidates[idx] # sample the next node according to the proposal distribution
            d_curr = self._cache.degree[walk[-1]] # p(next_node | current_node) under the uniform random walk proposal is 1 / degree(current_node)
            if d_curr == 0 or q_probs[idx] <= 0.0:
                break
            log_weight += -np.log(d_curr) - np.log(q_probs[idx]) # accumulate log importance weight for numerical stability
            walk.append(next_node)
        return walk, np.exp(log_weight)

    def _length_weights(self, root_node: int):
        lp_cache = self._naive_mc._length_prob_cache
        if root_node not in lp_cache:
            lp_cache[root_node] = self._naive_mc._estimate_length_probabilities(root_node)
        lp = lp_cache[root_node]
        lengths = list(lp.keys())
        w = np.array([lp[l] for l in lengths], dtype=float) # use the naive MC length probabilities as the sampling distribution over walk lengths
        s = w.sum() # normalization constant for length distribution
        return lengths, (w / s if s > 0 else w)

    def compute_proportions(self, root_node: int, num_samples: int = 1000) -> Dict[str, float]:
        """
        Compute the TAWE proportions for a given root node using importance sampling.

        Args:
            root_node (int): The root node for which to compute the TAWE proportions.
            num_samples (int): The number of walks to sample.

        Returns:
            Dict[str, float]: A dictionary mapping canonical walk labels to their estimated proportions.
        """
        lengths, weights_len = self._length_weights(root_node)
        if weights_len.sum() == 0:
            return {}
        weighted_counts = defaultdict(float)
        total_weight = 0.0
        for _ in range(num_samples):
            length = int(np.random.choice(lengths, p=weights_len))
            walk, w = self._sample_walk_with_weight(root_node, length)
            if len(walk) != length + 1:
                continue
            label = canonical_walk_label(walk, root_node=root_node, graph=self.graph)
            weighted_counts[label] += w # accumulate the importance weight for this walk's canonical label
            total_weight += w
        if total_weight == 0:
            return {}
        return {k: v / total_weight for k, v in weighted_counts.items()} # normalize the weighted counts to get the estimated proportions 


class DegreeBiasedTAWE(ImportanceSampledTAWE):
    def _proposal_arrays(self, walk):
        curr = walk[-1]
        return self._cache.neighbors[curr], self._cache.db_p[curr]


class InvDegreeBiasedTAWE(ImportanceSampledTAWE):
    def _proposal_arrays(self, walk):
        curr = walk[-1]
        return self._cache.neighbors[curr], self._cache.idb_p[curr]


class Node2VecStyleTAWE(ImportanceSampledTAWE):
    """
    Node2Vec-style proposal distribution with parameters p and q:
    - p controls the likelihood of immediately revisiting a node in the walk (return parameter)
    - q controls the likelihood of exploring outward nodes (in-out parameter)
    """
    def __init__(self, graph, max_walk_length=5, p=1.0, q=0.5, cache=None):
        super().__init__(graph, max_walk_length, cache)
        self.p = p
        self.q = q
        self._inv_p = 1.0 / p
        self._inv_q = 1.0 / q

    def _proposal_arrays(self, walk):
        curr = walk[-1]
        nbrs = self._cache.neighbors[curr]
        if not nbrs:
            return [], np.array([])
        if len(walk) == 1:
            return nbrs, self._cache.uniform_p[curr]
        prev = walk[-2]
        weights = np.ones(len(nbrs), dtype=float)
        for i, nbr in enumerate(nbrs):
            if nbr == prev:
                weights[i] = self._inv_p
            elif nbr in self._cache.nbr_set[prev]:
                weights[i] = 1.0
            else:
                weights[i] = self._inv_q
        weights /= weights.sum()
        return nbrs, weights


class ControlVariateTAWE:
    """
    Post-hoc variance reduction via role-based control variates.

    For each node v with structural role r:
        f(v)    = naive MC proportion estimate (the target estimator)
        g(v)    = role baseline: mean proportion per pattern across all
                  fit-split nodes of the same role r

    Corrected estimate per pattern k:
        f_cv(v, k) = (1 - alpha_k) * f(v, k) + alpha_k * g(k)
    where alpha_k is the per-pattern blending factor based on R² of the baseline.
    """
    def __init__(self, graph: nx.Graph, node_roles: Dict[int, str], max_walk_length: int = 5, alpha_max: float = 0.9):
        self.graph        = graph
        self.node_roles   = node_roles
        self._mc          = MonteCarloTAWE(graph, max_walk_length)
        self._role_baseline: Dict[str, Dict[str, float]] = {}
        self._role_alpha:    Dict[str, Dict[str, float]] = {}
        self.alpha_max = alpha_max

    def fit(self, training_nodes: List[int], num_samples: int = 500) -> None:
        """
        For each pattern, compute how much of the cross-node variance within a role can be explained
        by just knowing the role mean (baseline). This determines how much to blend the baseline into the 
        final estimate for nodes of that role.
        """
        role_estimates: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        for node in training_nodes:
            role = self.node_roles.get(node, "other")
            est  = self._mc.compute_proportions(node, num_samples) # compute the naive MC estimate for this node
            role_estimates[role].append(est) # collect naive MC estimates for all training nodes, grouped by their structural role

        for role, estimates in role_estimates.items(): # for each role, compute the baseline and alpha blending factors based on the estimates of all nodes with that role
            all_patterns: set = set()
            for est in estimates:
                all_patterns.update(est.keys()) # collect the set of all patterns that appear in the estimates for this role

            baseline: Dict[str, float] = {}
            alpha:    Dict[str, float] = {}

            for pattern in all_patterns:
                vals = np.array([est.get(pattern, 0.0) for est in estimates])
                mu   = float(vals.mean())
                baseline[pattern] = mu # the baseline for this pattern is the mean estimated proportion across all training nodes of this role

                if len(vals) > 1:
                    var_total = float(np.var(vals)) # the total variance of the naive MC estimates for this pattern across training nodes of this role

                    if var_total < 1e-12:
                        alpha[pattern] = 0.5 # if there's essentially no variance, we can't reliably estimate R^2, so we use a default blending factor
                    else:
                        residuals    = vals - mu
                        var_residual = float(np.var(residuals))
                        r_squared    = 1.0 - (var_residual / var_total)
                        alpha[pattern] = float(np.clip(r_squared, 0.0, self.alpha_max)) # blend more towards the baseline for patterns where the baseline explains more of the variance, capped by alpha_max to prevent over-reliance on the baseline
                else:
                    alpha[pattern] = 0.0

            self._role_baseline[role] = baseline
            self._role_alpha[role]    = alpha

    def compute_proportions(self, root_node: int, num_samples: int = 500) -> Dict[str, float]:
        role     = self.node_roles.get(root_node, "other")
        f_est    = self._mc.compute_proportions(root_node, num_samples)
        baseline = self._role_baseline.get(role, {})
        alpha    = self._role_alpha.get(role, {})

        if not baseline:
            return f_est

        all_patterns = set(f_est.keys()) | set(baseline.keys())
        corrected: Dict[str, float] = {}
        for k in all_patterns:
            f_k = f_est.get(k, 0.0)
            g_k = baseline.get(k, 0.0)
            a_k = alpha.get(k, 0.0)
            corrected[k] = (1.0 - a_k) * f_k + a_k * g_k # near alpha=0: rely mostly on the node's own estimate, near alpha=1: rely mostly on the role baseline, capped by MAX_ALPHA to prevent over-reliance on the baseline

        corrected = {k: max(v, 0.0) for k, v in corrected.items()}
        total = sum(corrected.values())
        if total == 0:
            return f_est
        return {k: v / total for k, v in corrected.items()}


def topological_anonymous_walk(walk: List[int], root_node: int,
                                graph: nx.Graph) -> str:
    """Convenience wrapper for TAW labeling with hop distances."""
    return canonical_walk_label(walk, root_node=root_node, graph=graph)


def count_unique_tawes(graph: nx.Graph, walk_length: int) -> int:
    """Count unique TAWEs by enumerating all walks."""
    unique_labels = set()
    for root_node in graph.nodes():
        tawe_exact = TAWEExact(graph, max_walk_length=walk_length, max_neighborhood_radius=2)
        neighborhood = tawe_exact.get_neighborhood(root_node, tawe_exact.max_neighborhood_radius) # get the neighborhood around this root node
        all_walks = tawe_exact.enumerate_all_walks(neighborhood, root_node, walk_length) # enumerate all walks from this root node
        for walk in all_walks:
            label = canonical_walk_label(walk, root_node=root_node, graph=neighborhood) # get the canonical label for this walk
            unique_labels.add(label)
    return len(unique_labels)


def compute_exact_embeddings(
    graph: nx.Graph,
    max_walk_length: int,
    max_neighborhood_radius: int,
) -> Dict[int, Dict[str, float]]:
    """Compute exact TAWE embeddings for all nodes in the graph."""
    exact_tawe = TAWEExact(
        graph,
        max_walk_length=max_walk_length,
        max_neighborhood_radius=max_neighborhood_radius,
    )
    return exact_tawe.compute_embeddings()

