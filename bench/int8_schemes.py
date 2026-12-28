"""Which int8 scheme keeps the most neighbours? No graph: exact scan over decoded vectors.

    python bench/int8_schemes.py --data glove-100-angular.hdf5 --out results/glove_int8_schemes.json

Scanning exactly isolates the quantisation loss from the graph-search loss. Every scheme
stores one byte per dimension; the per-vector ones add one float32 per vector.
"""

from __future__ import annotations

import argparse
import json

import faiss
import h5py
import numpy as np


def encode(Y, step):
    return np.clip(np.rint(Y / step), -127, 127).astype(np.float32)


def norm(A):
    return np.linalg.norm(A, axis=1, keepdims=True)


def schemes(Y, rotated):
    """Yield (name, decoded vectors)."""
    r = "rotation, " if rotated else ""
    top, sd = np.abs(Y).max(), Y.std()
    yield r + "one global scale", encode(Y, top / 127) * (top / 127)
    s = 4 * sd / 127
    yield r + "one global scale, clipped at 4 std", encode(Y, s) * s
    s = np.abs(Y).max(axis=0) / 127
    yield r + "one scale per dimension", encode(Y, s) * s
    s = np.abs(Y).max(axis=1, keepdims=True) / 127
    C = encode(Y, s)
    yield r + "one scale per vector", C * s
    yield r + "one scale per vector, length kept", C * (norm(Y) / norm(C))
    if rotated:
        mu = Y.mean(axis=0)
        Z = Y - mu
        C = encode(Z, np.abs(Z).max(axis=1, keepdims=True) / 127)
        yield r + "one scale per vector, length kept, mean removed", mu + C * (norm(Z) / norm(C))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="angular (cosine) ann-benchmarks file")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = h5py.File(a.data, "r")
    X, Q = f["train"][: a.n].astype(np.float32), f["test"][: a.nq].astype(np.float32)
    X, Q = X / norm(X), Q / norm(Q)
    dim = X.shape[1]

    def top10(A, B):
        index = faiss.IndexFlatIP(dim)
        index.add(A)
        return index.search(B, 10)[1]

    truth = top10(X, Q)
    R = np.linalg.qr(np.random.default_rng(1).standard_normal((dim, dim)))[0].astype(np.float32)
    res = {}
    for rotated in (False, True):
        Y, B = (X @ R, Q @ R) if rotated else (X, Q)
        for name, D in schemes(Y, rotated):
            hits = [len(set(p) & set(t)) for p, t in zip(top10(D, B), truth, strict=True)]
            res[name] = float(np.mean(hits)) / 10
            print(f"{res[name]:.4f}  {name}", flush=True)
    with open(a.out, "w") as fh:
        json.dump({"n": len(X), "nq": len(Q), "recall_at_10_exact_scan": res}, fh, indent=1)


if __name__ == "__main__":
    main()
