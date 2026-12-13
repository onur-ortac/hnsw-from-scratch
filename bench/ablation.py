"""Which parts of HNSW matter? Each variant changes one thing.

Reports, for each variant and ef, recall@10 and *distance evaluations per query*, a
hardware-independent cost measure (no timing noise, no thread effects).

    python bench/ablation.py --data data/sift-128-euclidean.hdf5 --n 200000 --out results/ablation_sift200k.json
    python bench/ablation.py --synthetic --out results/ablation_clustered.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minihnsw import BruteForceIndex, HNSWIndex, recall_at_k

VARIANTS = {
    "HNSW (heuristic, hierarchy)": {},
    "no heuristic (M closest)": {"heuristic": False},
    "no hierarchy (flat NSW)": {"level_mult": 0.0},
    "neither": {"heuristic": False, "level_mult": 0.0},
    "M=8": {"M": 8},
    "M=32": {"M": 32},
    "efC=50": {"ef_construction": 50},
}
EFS = [10, 16, 24, 32, 48, 64, 96, 128, 256]


def clustered(n, nq, dim=32, latent=4, n_clusters=200, seed=0):
    """Many tight clusters in a low-dimensional latent space: the case where the paper
    says the neighbour heuristic matters most."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, latent)) * 10
    proj = rng.standard_normal((latent, dim))
    Z = centers[rng.integers(0, n_clusters, n + nq)] + 0.3 * rng.standard_normal((n + nq, latent))
    X = (Z @ proj).astype(np.float32)
    return X[:n], X[n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.synthetic:
        X, Q = clustered(a.n, a.nq)
        name = f"clustered-{a.n // 1000}k"
    else:
        import h5py

        f = h5py.File(a.data, "r")
        X = np.ascontiguousarray(f["train"][: a.n], np.float32)
        Q = np.ascontiguousarray(f["test"][: a.nq], np.float32)
        name = f"{Path(a.data).stem}-{a.n // 1000}k"
    bf = BruteForceIndex(X.shape[1])
    bf.add_items(X)
    gt, _ = bf.knn_query(Q, 10)
    HNSWIndex(X.shape[1]).add_items(X[:5000])  # compile

    res = {"dataset": name, "n": len(X), "variants": {}}
    for vname, kw in VARIANTS.items():
        h = HNSWIndex(X.shape[1], **kw)
        t = time.perf_counter()
        h.add_items(X)
        bt = time.perf_counter() - t
        pts = []
        for ef in EFS:
            ids, _ = h.knn_query(Q, 10, ef=ef)
            pts.append(
                {
                    "ef": ef,
                    "recall": recall_at_k(ids, gt),
                    "dist_evals": float(h.last_query_distance_evals.mean()),
                }
            )
        res["variants"][vname] = {"params": kw, "build_s": bt, "points": pts, "stats": h.stats()}
        print(
            vname,
            f"build {bt:.1f}s",
            [(p["ef"], round(p["recall"], 3), round(p["dist_evals"])) for p in pts],
            flush=True,
        )
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
