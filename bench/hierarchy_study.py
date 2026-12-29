"""On which data do HNSW's upper layers help?

For every dataset two graphs are built, HNSW and flat NSW (``level_mult=0``), and each
query is answered from several starting points on layer 0:

* ``hnsw``      HNSW graph, start found by descending the upper layers (normal HNSW)
* ``flat``      flat graph, start = a random node per query (averages out start-point luck)
* ``fixed``     flat graph, start = first inserted node (what the README ablation measures)
* ``layer0``    HNSW's own layer 0, same random starts (layers used in the build only)
* ``seeds16`` / ``seeds64``  flat graph, start = best of 16 / 64 random nodes per query
* ``oracle``    flat graph, start = the true nearest neighbour (the floor: no navigation)

Cost = distance computations per query, including the ones spent choosing the start.
``flat - oracle`` is the price of walking to the right region; that price is all the
layers can save.

    python bench/hierarchy_study.py dimension --out results/hierarchy/dimension.json
    python bench/hierarchy_study.py clusters  --out results/hierarchy/clusters.json
    python bench/hierarchy_study.py size      --out results/hierarchy/size.json
    python bench/hierarchy_study.py real --datadir data --out results/hierarchy/real.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minihnsw import BruteForceIndex, HNSWIndex, recall_at_k
from minihnsw import _kernels as K

EFS = [10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
STOP_RECALL = 0.995  # no need to sweep ef beyond this
BIG_EF = 512


# ------------------------------------------------------------------------ data
def make_data(n, nq, d, seed, n_clusters=0, sep=0.0, ambient=None):
    """Isotropic Gaussian blobs (std 1) in ``d`` dimensions.

    ``n_clusters=0``: a single blob. Otherwise centres are drawn from N(0, s^2 I) with s
    chosen so the *typical distance between two centres* is ``sep`` times the typical
    distance between two points of the same cluster. That ratio, unlike s, means the
    same thing in every dimension. ``ambient``: rotate isometrically into more dimensions.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n + nq, d))
    if n_clusters:
        centers = rng.standard_normal((n_clusters, d)) * sep
        Z += centers[rng.integers(0, n_clusters, n + nq)]
    if ambient and ambient > d:
        basis = np.linalg.qr(rng.standard_normal((ambient, d)))[0]
        Z = Z @ basis.T
    X = Z.astype(np.float32)
    return X[:n], X[n:]


def load_real(name, datadir, n, nq):
    datadir = Path(datadir)
    if name == "geonames":  # world towns, (lat, lon) -> unit sphere: real, 2-d, clustered
        import zipfile

        with zipfile.ZipFile(datadir / "cities500.zip") as z:
            rows = z.read("cities500.txt").decode("utf8").splitlines()
        ll = np.radians(np.array([r.split("\t")[4:6] for r in rows], float))
        P = np.c_[np.cos(ll[:, 0]) * np.cos(ll[:, 1]), np.cos(ll[:, 0]) * np.sin(ll[:, 1]), np.sin(ll[:, 0])]
        P = np.random.default_rng(0).permutation(np.unique(P, axis=0)).astype(np.float32)
        return P[:-nq][:n], P[-nq:], "l2"
    import h5py

    f = h5py.File(datadir / f"{name}.hdf5", "r")
    X, Q = f["train"][:], f["test"][:]
    X = X[np.random.default_rng(0).permutation(len(X))[:n]]
    Q = Q[np.random.default_rng(1).permutation(len(Q))[:nq]]
    if name.endswith("angular"):  # drop zero vectors; cosine = L2 on normalised vectors
        X, Q = (A[np.linalg.norm(A, axis=1) > 0] for A in (X, Q))
        X, Q = (A / np.linalg.norm(A, axis=1, keepdims=True) for A in (X, Q))
    return np.ascontiguousarray(X, np.float32), np.ascontiguousarray(Q, np.float32), "l2"


# ------------------------------------------------------------------------ data statistics
def intrinsic_dim(gt_dist2):
    """Levina-Bickel MLE of local intrinsic dimension from exact k-NN squared distances,
    averaged over queries as in MacKay & Ghahramani (mean of the inverses)."""
    r = np.sqrt(np.maximum(gt_dist2.astype(np.float64), 0))
    r = r[r[:, 0] > 0]
    inv = np.log(r[:, -1:] / r[:, :-1]).mean(1)
    return float(1.0 / inv.mean())


def hubness(X, k=10, m=20_000, seed=0):
    """Skewness of the k-occurrence counts, on a random subsample of ``m`` points."""
    S = X[np.random.default_rng(seed).permutation(len(X))[:m]]
    bf = BruteForceIndex(S.shape[1])
    bf.add_items(S)
    ids, _ = bf.knn_query(S, k + 1)
    ids = np.where(ids == np.arange(len(S))[:, None], -1, ids)
    c = np.bincount(ids[ids >= 0], minlength=len(S)).astype(float)
    return float(((c - c.mean()) ** 3).mean() / c.std() ** 3)


@njit(cache=True)
def reachable(links0, cnt0, start):
    """Fraction of nodes a walk on layer 0 can reach from ``start``."""
    n = links0.shape[0]
    seen = np.zeros(n, np.uint8)
    stack = np.empty(n, np.int32)
    stack[0] = start
    seen[start] = 1
    top, tot = 1, 1
    while top:
        top -= 1
        u = stack[top]
        for j in range(cnt0[u]):
            v = links0[u, j]
            if not seen[v]:
                seen[v] = 1
                stack[top] = v
                top += 1
                tot += 1
    return tot / n


# ------------------------------------------------------------------------ search
@njit(parallel=True, fastmath=True, cache=True)
def search_from(X, Q, k, ef, metric, G, starts, nt):
    """Layer-0 search where query i starts at node starts[i]."""
    n, nq = X.shape[0], Q.shape[0]
    out = np.full((nq, k), -1, np.int64)
    nd = np.zeros(nq, np.int64)
    chunk = (nq + nt - 1) // nt
    for t in prange(nt):
        _search_chunk(X, Q, k, ef, metric, G, starts, t * chunk, min(nq, (t + 1) * chunk), n, out, nd)
    return out, nd


@njit(fastmath=True, cache=True)
def _search_chunk(X, Q, k, ef, metric, G, starts, lo, hi, n, out, nd):
    vis = np.zeros(n, np.uint32)
    cd, ci = np.empty(n, np.float32), np.empty(n, np.int32)
    rd, ri = np.empty(ef + 1, np.float32), np.empty(ef + 1, np.int32)
    wd, wi = np.empty(ef + 1, np.float32), np.empty(ef + 1, np.int32)
    ep, stats, no_filter = np.empty(1, np.int32), np.zeros(1, np.int64), np.empty(0, np.uint8)
    no_scales = np.empty(0, np.float32)  # float32 storage: no int8 scales
    for i in range(lo, hi):
        ep[0] = starts[i]
        stats[0] = 1
        nr = K.search_layer(X, no_scales, Q[i], ep, 1, ef, 0, metric, G, vis, np.uint32(i - lo + 1), cd, ci, rd, ri,
                            no_filter, stats)  # fmt: skip
        nd[i] = stats[0]
        K.sorted_results(rd, ri, nr, wd, wi)
        for j in range(min(k, nr)):
            out[i, j] = wi[j]


def best_of_random(X, Q, s, seed):
    """Per query: the closest of s random nodes."""
    rng = np.random.default_rng(seed)
    cand = rng.integers(0, len(X), (len(Q), s))
    d = np.stack([((X[c] - q) ** 2).sum(1) for c, q in zip(cand, Q, strict=True)])
    return cand[np.arange(len(Q)), d.argmin(1)].astype(np.int32)


def sweep(run, gt):
    pts = []
    for ef in EFS:
        ids, nd = run(ef)
        pts.append({"ef": ef, "recall": recall_at_k(ids, gt), "dist_evals": float(nd.mean())})
        if pts[-1]["recall"] >= STOP_RECALL:
            break
    return pts


# ------------------------------------------------------------------------ one experiment cell
def run_cell(X, Q, seed=0, M=16, efc=200, stats=True, **tag):
    n, dim = X.shape
    bf = BruteForceIndex(dim)
    bf.add_items(X)
    gt100, gd = bf.knn_query(Q, 100)
    gt = gt100[:, :10]
    cell = {**tag, "n": n, "dim": dim, "seed": seed, "lid": intrinsic_dim(gd)}
    if stats:
        cell["hubness"] = hubness(X)

    graphs = {}
    for name, kw in (("hnsw", {}), ("flat", {"level_mult": 0.0})):
        h = HNSWIndex(dim, M=M, ef_construction=efc, seed=seed, **kw)
        t = time.perf_counter()
        h.add_items(X)
        cell[f"build_s_{name}"] = time.perf_counter() - t
        cell[f"reach_{name}"] = reachable(h.links0, h.cnt0, 0)
        cell[f"degree_{name}"] = float(h.cnt0.mean())
        graphs[name] = h
    hn, fl = graphs["hnsw"], graphs["flat"]
    nt = get_num_threads()

    def layered(ef):
        ids, _ = hn.knn_query(Q, 10, ef=ef)
        return ids, hn.last_query_distance_evals

    def start_at(h, starts, extra=0):
        def go(ef):
            ids, nd = search_from(h.X, Q, 10, ef, K.L2, h._G, starts, nt)
            return ids, nd + extra

        return go

    zero = np.zeros(len(Q), np.int32)
    rand = np.random.default_rng(seed + 100).integers(0, n, len(Q)).astype(np.int32)
    arms = {
        "hnsw": layered,
        "flat": start_at(fl, rand),
        "fixed": start_at(fl, zero),
        "layer0": start_at(hn, rand),
        "seeds16": start_at(fl, best_of_random(X, Q, 16, seed), 15),
        "seeds64": start_at(fl, best_of_random(X, Q, 64, seed), 63),
        "oracle": start_at(fl, gt[:, 0].astype(np.int32)),
    }
    cell["arms"] = {a: sweep(f, gt) for a, f in arms.items()}
    cell["ratio"] = saving(cell)
    return cell


def cost_at(points, target):
    """Distance computations needed for ``target`` recall: log-linear interpolation
    between the two ef values around it; the cheapest point if even ef=10 is above it;
    None if no ef gets there."""
    if points[0]["recall"] >= target:
        return points[0]["dist_evals"]
    for a, b in pairwise(points):
        if a["recall"] < target <= b["recall"]:
            w = (target - a["recall"]) / (b["recall"] - a["recall"])
            return float(np.exp((1 - w) * np.log(a["dist_evals"]) + w * np.log(b["dist_evals"])))
    return None


def saving(cell, target=0.95, other="flat"):
    """cost(flat) / cost(HNSW) at equal recall. 2.0 = the layers halve the work."""
    a, b = cost_at(cell["arms"][other], target), cost_at(cell["arms"]["hnsw"], target)
    return None if a is None or b is None else a / b


# ------------------------------------------------------------------------ experiments
def exp_dimension(a):
    for d in (2, 4, 8, 16, 32, 64):
        for seed in range(a.seeds):
            X, Q = make_data(a.n, a.nq, d, seed)
            yield run_cell(X, Q, seed, d=d, ambient=d)
    for d in (4, 16):  # same intrinsic dimension, 128 stored coordinates
        for seed in range(a.seeds):
            X, Q = make_data(a.n, a.nq, d, seed, ambient=128)
            yield run_cell(X, Q, seed, d=d, ambient=128)


def exp_clusters(a):
    for d in (4, 16, 64):
        for c in (10, 100, 1000):
            for sep in (1, 3, 10, 30):
                for seed in range(a.seeds):
                    X, Q = make_data(a.n, a.nq, d, seed, c, sep)
                    yield run_cell(X, Q, seed, d=d, n_clusters=c, sep=sep)


def exp_size(a):
    for d in (2, 4, 8, 32):
        for n in (10_000, 30_000, 100_000, 300_000, 1_000_000):
            if d == 32 and n > 300_000:  # slow, and the answer is already flat
                continue
            for seed in range(a.seeds if n <= 100_000 else 1):
                X, Q = make_data(n, a.nq, d, seed)
                yield run_cell(X, Q, seed, stats=False, d=d)


def exp_real(a):
    for name in ("geonames", "fashion-mnist-784-euclidean", "sift-128-euclidean", "nytimes-256-angular",
                 "glove-100-angular"):  # fmt: skip
        X, Q, _ = load_real(name, a.datadir, a.n, a.nq)
        for seed in range(a.seeds):  # the seed changes insertion order and levels
            yield run_cell(X[np.random.default_rng(seed).permutation(len(X))], Q, seed, name=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["dimension", "clusters", "size", "real"])
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--datadir", default="data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells, t0 = [], time.perf_counter()
    for c in globals()[f"exp_{a.experiment}"](a):
        cells.append(c)
        out.write_text(json.dumps({"experiment": a.experiment, "args": vars(a), "cells": cells}, indent=1))
        tag = {k: c[k] for k in ("name", "d", "ambient", "n_clusters", "sep", "n", "seed") if k in c}
        cost = {k: cost_at(p, 0.95) for k, p in c["arms"].items()}
        cost = {k: round(v) if v else None for k, v in cost.items()}
        r = f"{c['ratio']:.2f}" if c["ratio"] else "-"
        print(f"{time.perf_counter() - t0:6.0f}s {tag} lid={c['lid']:.1f} ratio={r} cost@.95={cost} "
              f"reach={c['reach_hnsw']:.3f}/{c['reach_flat']:.3f} "
              f"maxrec={c['arms']['hnsw'][-1]['recall']:.3f}/{c['arms']['flat'][-1]['recall']:.3f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
