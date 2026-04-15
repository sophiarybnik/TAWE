import numpy as np

def jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Compute Jensen-Shannon divergence between two probability distributions."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log((p + eps) / (m + eps))) + 0.5 * np.sum(
        q * np.log((q + eps) / (m + eps))
    )

