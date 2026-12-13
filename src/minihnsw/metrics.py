from __future__ import annotations

import numpy as np


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int | None = None) -> float:
    """Mean fraction of the true k nearest neighbours that were returned (k-recall@k)."""
    found = np.asarray(found)
    truth = np.asarray(truth)
    k = found.shape[1] if k is None else k
    hits = 0
    for f, t in zip(found[:, :k], truth[:, :k], strict=True):
        hits += len(np.intersect1d(f, t, assume_unique=False))
    return hits / (k * found.shape[0])
