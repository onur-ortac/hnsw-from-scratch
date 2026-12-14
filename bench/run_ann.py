"""Recall / speed benchmark on ann-benchmarks HDF5 datasets.

    python bench/run_ann.py --data data/sift-128-euclidean.hdf5 --n 1000000 --out results/sift1m.json

Measures, for minihnsw, hnswlib and faiss (HNSW + exact flat), the build time and,
for a sweep of ef values, 10-recall@10 against the dataset's exact ground truth and
throughput. Throughput is reported two ways:

* batch QPS with all threads (``--threads``), the number ANN benchmarks usually quote
* single-thread, one-query-at-a-time latency, closer to a RAG request path
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minihnsw import BruteForceIndex, HNSWIndex, recall_at_k

EFS = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]


def load(path, n, nq):
    f = h5py.File(path, "r")
    metric = {"euclidean": "l2", "angular": "cosine"}[f.attrs["distance"]]
    X = np.ascontiguousarray(f["train"][:n], dtype=np.float32)
    Q = np.ascontiguousarray(f["test"][:nq], dtype=np.float32)
    gt = None
    if n >= f["train"].shape[0]:
        gt = f["neighbors"][:nq, :10]
    return X, Q, gt, metric


def timed(fn, *a, **kw):
    t = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t


def latency(query_one, Q, n=300):
    ts = []
    for q in Q[:n]:
        t = time.perf_counter()
        query_one(q)
        ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3
    return float(np.median(ts)), float(np.percentile(ts, 99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--nq", type=int, default=10_000)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--libs", default="minihnsw,brute,hnswlib,faiss")
    ap.add_argument("--quantize", default=None)
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--rerank-k", type=int, default=0, help="re-rank this many candidates with float vectors")
    ap.add_argument("--save-index", default=None)
    ap.add_argument("--load-index", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import numba

    numba.set_num_threads(a.threads)
    X, Q, gt, metric = load(a.data, a.n, a.nq)
    print(f"data {X.shape} queries {Q.shape} metric {metric}", flush=True)

    res = {
        "dataset": Path(a.data).stem, "n": int(X.shape[0]), "dim": int(X.shape[1]), "nq": int(Q.shape[0]),
        "metric": metric, "M": a.M, "ef_construction": a.efc, "threads": a.threads,
        "machine": {"cpu_count": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version()},
        "runs": {},
    }  # fmt: skip
    libs = a.libs.split(",")

    # ---- exact baseline (and ground truth when the subset has none)
    bf = BruteForceIndex(X.shape[1], metric)
    bf.add_items(X)
    (bf_ids, _), t_bf = timed(bf.knn_query, Q, 10)
    if gt is None:
        gt = bf_ids
    else:
        print(f"numpy brute-force recall vs file gt: {recall_at_k(bf_ids, gt):.4f}")
    lat = latency(lambda q: bf.knn_query(q[None], 10), Q, 100)
    res["runs"]["brute_numpy"] = {"build_s": 0.0, "points": [{"ef": None, "recall": recall_at_k(bf_ids, gt),
                                  "qps": Q.shape[0] / t_bf, "lat_ms_p50": lat[0], "lat_ms_p99": lat[1]}]}  # fmt: skip
    print(f"brute numpy: {Q.shape[0] / t_bf:,.0f} qps batch, {lat[0]:.2f} ms/query single", flush=True)

    def sweep(name, set_ef, batch, one, build_s, extra=None):
        pts = []
        for ef in EFS:
            set_ef(ef)
            batch(Q[:200])  # warm
            ids, t = timed(batch, Q)
            r = recall_at_k(ids, gt)
            p50, p99 = latency(one, Q)
            pts.append({"ef": ef, "recall": r, "qps": Q.shape[0] / t, "lat_ms_p50": p50, "lat_ms_p99": p99})
            print(
                f"  {name:10s} ef={ef:4d} recall={r:.4f} qps={Q.shape[0] / t:9,.0f} p50={p50:.3f}ms",
                flush=True,
            )
            if r > 0.9995:
                break
        res["runs"][name] = {"build_s": build_s, "points": pts, **(extra or {})}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))

    if "minihnsw" in libs:
        if a.load_index:
            h = HNSWIndex.load(a.load_index)
            build_s = json.loads(Path(a.load_index + ".build.json").read_text())["build_s"]
        else:
            warm = HNSWIndex(X.shape[1], metric, a.M, a.efc, quantize=a.quantize, rotate=not a.no_rotate)
            warm.add_items(X[:5000])  # JIT compile (serial + parallel kernels) outside the timer
            warm.knn_query(Q[:10])
            h = HNSWIndex(X.shape[1], metric, a.M, a.efc, quantize=a.quantize, rotate=not a.no_rotate)
            _, build_s = timed(h.add_items, X, verbose=True)
            if a.save_index:
                h.save(a.save_index)
                Path(a.save_index + ".build.json").write_text(json.dumps({"build_s": build_s}))
        print(f"minihnsw build {build_s:.1f}s  {h.stats()}", flush=True)
        state = {"ef": 10}

        rr = {"rerank": X, "rerank_k": a.rerank_k} if a.rerank_k else {}

        def one(q):
            numba.set_num_threads(1)
            h.knn_query(q[None], 10, ef=state["ef"], **rr)

        def batch(Qb):
            numba.set_num_threads(a.threads)
            return h.knn_query(Qb, 10, ef=state["ef"], **rr)[0]

        sweep("minihnsw", lambda ef: state.update(ef=ef), batch, one, build_s, {"stats": h.stats()})
        numba.set_num_threads(a.threads)
        del h

    if "hnswlib" in libs:
        import hnswlib

        space = {"l2": "l2", "cosine": "cosine"}[metric]
        p = hnswlib.Index(space, X.shape[1])
        p.init_index(X.shape[0], M=a.M, ef_construction=a.efc, random_seed=0)
        p.set_num_threads(a.threads)
        _, b_mt = timed(p.add_items, X)
        print(f"hnswlib build {b_mt:.1f}s ({a.threads} threads)", flush=True)

        def one(q):
            p.set_num_threads(1)
            p.knn_query(q[None], 10)

        def batch(Qb):
            p.set_num_threads(a.threads)
            return p.knn_query(Qb, 10)[0]

        sweep("hnswlib", p.set_ef, batch, one, b_mt, {"build_threads": a.threads})
        del p

    if "faiss" in libs:
        import faiss

        faiss.omp_set_num_threads(a.threads)
        Xf, Qf = X, Q
        if metric == "cosine":
            Xf = X / np.linalg.norm(X, axis=1, keepdims=True)
            Qf = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        mt = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
        fl = faiss.IndexFlat(X.shape[1], mt)
        fl.add(Xf)
        (_, fi), t = timed(fl.search, Qf, 10)
        res["runs"]["brute_faiss"] = {
            "build_s": 0.0,
            "points": [{"ef": None, "recall": recall_at_k(fi, gt), "qps": Q.shape[0] / t}],
        }
        print(f"faiss flat: {Q.shape[0] / t:,.0f} qps", flush=True)
        del fl
        f = faiss.IndexHNSWFlat(X.shape[1], a.M, mt)
        f.hnsw.efConstruction = a.efc
        _, b = timed(f.add, Xf)
        print(f"faiss hnsw build {b:.1f}s", flush=True)

        def setef(ef):
            f.hnsw.efSearch = ef

        def one(q):
            faiss.omp_set_num_threads(1)
            f.search(q[None], 10)

        def batch(Qb):
            faiss.omp_set_num_threads(a.threads)
            return f.search(Qb, 10)[1]

        sweep("faiss_hnsw", setef, batch, one, b, {"build_threads": a.threads})

    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
