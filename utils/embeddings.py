import numpy as np
from typing import Dict, List
from sklearn.preprocessing import normalize


def build_vocab(*embedding_dicts: Dict[int, Dict[str, float]]) -> List[str]:
    """
      Build a shared vocabulary of patterns from multiple embedding dicts.
      Each embedding dict maps node IDs to dicts of pattern probabilities.
      The resulting vocab is sorted for deterministic column ordering in matrices.
    """
    vocab = set()
    for emb_dict in embedding_dicts:
        for emb in emb_dict.values():
            vocab.update(emb.keys())
    return sorted(vocab)


def to_matrix(
    embeddings: Dict[int, Dict[str, float]],
    vocab: List[str],
    nodes: List[int],
) -> np.ndarray:
    """
    Convert embeddings to a dense float32 matrix of shape (n_nodes, vocab_size).
    Patterns not observed for a node get probability 0.0.
    Using a shared vocab guarantees that exact and MC matrices are column-aligned,
    which is required for cosine similarity comparison.
    """
    idx = {p: i for i, p in enumerate(vocab)}
    mat = np.zeros((len(nodes), len(vocab)), dtype=np.float32)
    for row, node in enumerate(nodes):
        for pattern, prob in embeddings[node].items():
            if pattern in idx:
                mat[row, idx[pattern]] = prob
    return mat


def per_node_cosine_similarity(
    X_exact: np.ndarray,
    X_mc: np.ndarray,
) -> np.ndarray:
    """
    Compute cosine similarity between corresponding rows of X_exact and X_mc.
    Returns a 1D array of length n_nodes.
    Rows are L2-normalised before taking the dot product so the result is
    the cosine of the angle between the two embedding vectors.
    """
    A = normalize(X_exact, norm="l2")
    B = normalize(X_mc,    norm="l2")
    return np.einsum("ij,ij->i", A, B)
