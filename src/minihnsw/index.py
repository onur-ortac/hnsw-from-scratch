"""Public API: ``HNSWIndex`` (approximate) and ``BruteForceIndex`` (exact)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numba
import numpy as np

from . import _kernels as K

_METRICS = {"l2": K.L2, "ip": K.IP, "cosine": K.IP}


def _as_matrix(X, dim: int) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != dim:
        raise ValueError(f"expected shape (n, {dim}), got {X.shape}")
    return np.ascontiguousarray(X)


def _normalise(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (X / n).astype(np.float32)


def _encode_int8(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int8 codes and one scale per row, so that x ~ scale * code.

    Each row is stretched until its own largest coordinate is 127, so every vector uses
    the whole int8 range. The stored scale is |x| / |code| rather than the step size: the
    decoded vector then has exactly the length of x, and rounding only changes its
    direction. Length errors matter for ranking because they shift all of a vector's
    inner products the same way.
    """
    step = np.abs(X).max(axis=1, keepdims=True) / np.float32(127.0)
    step[step == 0] = 1.0
    codes = np.rint(X / step)
    norm = np.linalg.norm(codes, axis=1)
    norm[norm == 0] = 1.0
    return codes.astype(np.int8), (np.linalg.norm(X, axis=1) / norm).astype(np.float32)


class HNSWIndex:
    """Hierarchical Navigable Small World index.

    Parameters
    ----------
    dim: vector dimension.
    metric: ``"l2"`` (squared Euclidean), ``"ip"`` (1 - dot) or ``"cosine"``.
    M: links per node on layers >= 1 (layer 0 gets ``2*M``).
    ef_construction: candidate-list size while inserting. Higher = better graph, slower build.
    ef: default candidate-list size at query time (``knn_query(..., ef=...)`` overrides).
    heuristic: use the diversity heuristic (Algorithm 4) instead of "M closest" (Algorithm 3).
    keep_pruned: back-fill with pruned candidates when the heuristic keeps fewer than M.
    seed: seeds the level draw, so builds are reproducible.
    level_mult: override mL = 1/ln(M); 0 disables the hierarchy (flat NSW).
    quantize: ``"int8"`` stores vectors as int8 codes, x ~ scale * code, with one
        float32 scale per vector (almost 4x less memory; see README).
    rotate: with int8, apply a random orthogonal rotation before quantising (default).
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 200,
        ef: int = 50,
        heuristic: bool = True,
        keep_pruned: bool = False,
        seed: int = 0,
        level_mult: float | None = None,
        quantize: str | None = None,
        rotate: bool = True,
    ):
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {sorted(_METRICS)}, got {metric!r}")
        if M < 2:
            raise ValueError("M must be >= 2")
        if quantize not in (None, "int8"):
            raise ValueError("quantize must be None or 'int8'")
        self.quantize = quantize
        # Random orthogonal rotation applied before int8 quantisation. It preserves L2 and
        # inner products exactly but spreads each vector's energy evenly over the
        # coordinates, so no single large coordinate sets the step size for the others.
        self.rotation = (
            np.linalg.qr(np.random.default_rng(seed + 1).standard_normal((dim, dim)))[0].astype(np.float32)
            if quantize and rotate
            else None
        )
        self.dim = int(dim)
        self.metric = metric
        self.M = int(M)
        self.M0 = 2 * self.M
        self.ef_construction = max(int(ef_construction), self.M)
        self.ef = int(ef)
        self.heuristic = bool(heuristic)
        self.keep_pruned = bool(keep_pruned)
        self.seed = int(seed)
        # level_mult=0 puts every node on layer 0: a flat NSW graph (used by the ablation)
        self.mL = 1.0 / math.log(self.M) if level_mult is None else float(level_mult)
        self._rng = np.random.default_rng(seed)

        self.n = 0
        self.X = np.empty((0, self.dim), np.int8 if quantize else np.float32)
        self.scales = np.empty(0, np.float32)  # one per vector with int8, else empty
        self.labels = np.empty(0, np.int64)
        self.levels = np.empty(0, np.int32)
        self.links0 = np.empty((0, self.M0), np.int32)
        self.cnt0 = np.empty(0, np.int32)
        self.upper_off = np.empty(0, np.int64)
        self.linksU = np.empty((0, self.M), np.int32)
        self.cntU = np.empty(0, np.int32)
        self.state = np.array([-1, -1], np.int64)  # entry point, max level
        self._label_to_id: dict[int, int] | None = None
        self.deleted: np.ndarray | None = None  # tombstones, see mark_deleted

    # ------------------------------------------------------------------ helpers
    def __len__(self) -> int:
        return self.n

    @property
    def _G(self):
        return (self.links0, self.cnt0, self.upper_off, self.linksU, self.cntU)

    def _prep(self, X) -> np.ndarray:
        X = _as_matrix(X, self.dim)
        return _normalise(X) if self.metric == "cosine" else X

    def _grow(self, m: int) -> np.ndarray:
        """Append room for m nodes; draw their levels and lay out upper-layer rows."""
        u = 1.0 - self._rng.random(m)
        lv = np.floor(-np.log(u) * self.mL).astype(np.int32)
        start_row = self.linksU.shape[0]
        off = np.full(m, -1, np.int64)
        has = lv > 0
        off[has] = start_row + np.concatenate([[0], np.cumsum(lv[has])[:-1]]).astype(np.int64)
        extra = int(lv[has].sum())

        self.levels = np.concatenate([self.levels, lv])
        self.upper_off = np.concatenate([self.upper_off, off])
        self.links0 = np.concatenate([self.links0, np.full((m, self.M0), -1, np.int32)])
        self.cnt0 = np.concatenate([self.cnt0, np.zeros(m, np.int32)])
        self.linksU = np.concatenate([self.linksU, np.full((extra, self.M), -1, np.int32)])
        self.cntU = np.concatenate([self.cntU, np.zeros(extra, np.int32)])
        return lv

    def _scratch(self, cap: int):
        efc = self.ef_construction
        return (
            np.zeros(cap, np.uint32),  # visited tags
            np.zeros(1, np.uint32),  # current tag
            np.empty(cap, np.float32),  # candidate heap
            np.empty(cap, np.int32),
            np.empty(efc + 1, np.float32),  # result heap
            np.empty(efc + 1, np.int32),
            np.empty(efc + 1, np.float32),  # sorted results
            np.empty(efc + 1, np.int32),
            np.empty(efc + 1, np.int32),  # entry points
            np.empty(self.M0 + 1, np.int32),  # selected
            np.empty(self.M0 + 1, np.float32),  # shrink buffers
            np.empty(self.M0 + 1, np.int32),
        )

    # ------------------------------------------------------------------ build
    def add_items(
        self,
        X,
        labels=None,
        parallel: bool = True,
        batch_frac: float = 0.002,
        max_batch: int = 4096,
        serial_prefix: int = 2000,
        intra_batch: bool = True,
        verbose: bool = False,
    ) -> None:
        """Insert vectors. ``labels`` are your own int ids (default: 0..n-1 in insertion order).

        ``parallel=True`` inserts in batches of at most ``batch_frac * len(self)`` (capped at
        ``max_batch``) whose members search the graph concurrently; the first
        ``serial_prefix`` nodes and any node that would become the new entry point are
        inserted one by one. ``parallel=False`` is the textbook one-at-a-time insert and
        builds exactly the same graph as ``ReferenceHNSW``. ``intra_batch`` adds each
        batch member's exact in-batch nearest neighbours to its candidates (members
        cannot see each other through the graph).
        """
        X = self._prep(X)
        m = X.shape[0]
        if m == 0:
            return
        if labels is None:
            labels = np.arange(self.n, self.n + m, dtype=np.int64)
        labels = np.asarray(labels, np.int64)
        if labels.shape != (m,):
            raise ValueError("labels must have one entry per vector")
        if self.quantize:
            if self.rotation is not None:
                X = X @ self.rotation
            X, scales = _encode_int8(X)
            self.scales = np.concatenate([self.scales, scales])
        start = self.n
        end = start + m
        self._grow(m)
        self.X = np.ascontiguousarray(np.concatenate([self.X, X]))
        self.labels = np.concatenate([self.labels, labels])
        self._label_to_id = None
        self._qscratch = None
        cap = self.X.shape[0]
        metric = _METRICS[self.metric]
        scr = self._scratch(cap)
        nt = numba.get_num_threads()
        par = parallel and nt > 1
        if par:
            pvis = np.zeros((nt, cap), np.uint32)
            ptags = np.zeros(nt, np.uint32)

        def serial(s, e):
            K.build_range(
                s, e, self.X, self.scales, self.levels, self._G, self.state, self.M, self.M0,
                self.ef_construction, metric, self.heuristic, self.keep_pruned, scr,
            )  # fmt: skip

        t0 = time.perf_counter()
        last = 0.0
        i = start
        while i < end:
            if not par or i < serial_prefix:
                e = min(end, i + 20_000) if not par else min(end, serial_prefix)
                serial(i, e)
            else:
                b = int(min(max_batch, max(1, batch_frac * i)))
                e = min(end, i + b)
                nodes = np.arange(i, e, dtype=np.int32)
                high = self.levels[i:e] > self.state[1]
                for node in nodes[high]:  # would-be entry points go first, one by one
                    serial(int(node), int(node) + 1)
                rest = nodes[~high]
                if rest.size:
                    entry, maxl = int(self.state[0]), int(self.state[1])
                    if intra_batch:
                        ii, idd = K.batch_knn(rest, self.X, self.scales, metric, self.M)
                    else:
                        ii, idd = np.full((rest.size, 0), -1, np.int64), np.empty((rest.size, 0), np.float32)
                    K.batch_connect(
                        rest, self.X, self.scales, self.levels, *self._G, entry, maxl, self.M,
                        self.ef_construction, metric, self.heuristic, self.keep_pruned, pvis, ptags, cap, ii, idd,
                    )  # fmt: skip
                    K.batch_backlink(
                        rest, self.X, self.scales, self.levels, *self._G, maxl, self.M, self.M0,
                        metric, self.heuristic, self.keep_pruned,
                    )  # fmt: skip
            i = e
            self.n = e
            dt = time.perf_counter() - t0
            if verbose and (dt - last > 10 or i == end):
                last = dt
                print(f"  inserted {i - start:>9,}/{m:,}  {dt:7.1f}s  {(i - start) / dt:,.0f}/s", flush=True)

    # ------------------------------------------------------------------ search
    def knn_query(
        self, Q, k: int = 10, ef: int | None = None, filter=None, brute_force_below: float = 0.02,
        rerank=None, rerank_k: int | None = None,
    ):  # fmt: skip
        """Return (labels, distances), each (n_queries, k), nearest first.

        ``rerank``: full-precision vectors in insertion order (an array or ``np.memmap``,
        so they can stay on disk). The graph search returns ``rerank_k`` candidates
        (default 4k, at most ef) and they are re-sorted by exact distance. Meant for
        ``quantize="int8"`` indexes.

        ``filter``: optional boolean mask over *labels* order of insertion, or a set /
        array of allowed labels. If fewer than ``brute_force_below`` of the points are
        allowed, the filtered subset is scanned exactly instead (graph search degrades
        badly when most of the graph is filtered out; see README, "What failed").
        Missing results (k > allowed points) come back as label -1, distance inf.
        """
        Q = self._prep(Q)
        Qr = Q @ self.rotation if self.rotation is not None else Q
        ef = self.ef if ef is None else int(ef)
        k = int(k)
        ks = k if rerank is None else max(k, min(rerank_k or 4 * k, max(ef, k)))
        if k < 1:
            raise ValueError("k must be >= 1")
        allowed = np.empty(0, np.uint8)
        mask = None
        if filter is not None:
            mask = self._filter_mask(filter)
        if self.deleted is not None and self.deleted.any():
            alive = np.ones(self.n, bool)
            alive[: self.deleted.shape[0]] = ~self.deleted[: self.n]
            mask = alive if mask is None else (mask & alive)
        if mask is not None:
            if mask.sum() < brute_force_below * max(self.n, 1):
                return self._brute_subset(Qr, k, np.flatnonzero(mask))
            allowed = mask.astype(np.uint8)
        nt = numba.get_num_threads()
        nt = max(1, min(nt, Q.shape[0]))
        # Visited-marker scratch is reused between calls: zeroing N words per query
        # would dominate single-query latency on a 1M index.
        v = getattr(self, "_qscratch", None)
        if v is None or v[0].shape[0] < nt or v[0].shape[1] < max(self.n, 1):
            v = (
                np.zeros((numba.get_num_threads(), max(self.n, 1)), np.uint32),
                np.zeros(numba.get_num_threads(), np.uint32),
            )
            self._qscratch = v
        visited, tags = v
        ids, d, nd = K.knn_batch(
            self.X, self.scales, self.n, Qr, ks, ef, _METRICS[self.metric], self._G,
            int(self.state[0]), int(self.state[1]), visited, tags, max(self.n, 1), allowed,
        )  # fmt: skip
        self.last_query_distance_evals = nd
        if rerank is not None:
            ids, d = self._rerank(Q, ids, rerank, k)
        return self._to_labels(ids), d

    def _rerank(self, Q, ids, R, k):
        out_i = np.full((Q.shape[0], k), -1, np.int64)
        out_d = np.full((Q.shape[0], k), np.inf, np.float32)
        for r in range(Q.shape[0]):
            c = ids[r][ids[r] >= 0]
            if c.size == 0:
                continue
            V = np.asarray(R[np.sort(c)], np.float32)  # sorted reads are kinder to a memmap
            c = np.sort(c)
            if self.metric == "cosine":
                V = _normalise(V)
            dd = pairwise_distances(Q[r : r + 1], V, self.metric)[0]
            o = np.argsort(dd)[:k]
            out_i[r, : o.size] = c[o]
            out_d[r, : o.size] = dd[o]
        return out_i, out_d

    def mark_deleted(self, labels) -> int:
        """Tombstone the given labels: they stay in the graph (so it stays connected)
        but are never returned. Returns how many were found. Re-adding an updated
        document = mark_deleted(old labels) + add_items(new vectors)."""
        if self.deleted is None or self.deleted.shape[0] < self.n:
            d = np.zeros(self.n, bool)
            if self.deleted is not None:
                d[: self.deleted.shape[0]] = self.deleted
            self.deleted = d
        m = self._filter_mask(np.asarray(labels).ravel())
        self.deleted |= m
        return int(m.sum())

    def _filter_mask(self, filter) -> np.ndarray:
        f = np.asarray(filter)
        if f.dtype == bool:
            if f.shape != (self.n,):
                raise ValueError("boolean filter must have one entry per indexed vector")
            return f
        if self._label_to_id is None:
            self._label_to_id = {int(lab): i for i, lab in enumerate(self.labels[: self.n])}
        mask = np.zeros(self.n, bool)
        for lab in np.ravel(f):
            i = self._label_to_id.get(int(lab))
            if i is not None:
                mask[i] = True
        return mask

    def _brute_subset(self, Q, k, sub):
        ids = np.full((Q.shape[0], k), -1, np.int64)
        d = np.full((Q.shape[0], k), np.inf, np.float32)
        if sub.size:
            Xs = self.X[sub].astype(np.float32) * self.scales[sub, None] if self.quantize else self.X[sub]
            dd = pairwise_distances(Q, Xs, self.metric)
            kk = min(k, sub.size)
            top = np.argsort(dd, axis=1)[:, :kk]
            ids[:, :kk] = sub[top]
            d[:, :kk] = np.take_along_axis(dd, top, axis=1)
        return self._to_labels(ids), d

    def _to_labels(self, ids):
        out = np.where(ids >= 0, self.labels[np.clip(ids, 0, None)] if self.n else -1, -1)
        return out.astype(np.int64)

    # ------------------------------------------------------------------ introspection
    def stats(self) -> dict:
        n = self.n
        lv = self.levels[:n]
        deg0 = self.cnt0[:n]
        return {
            "n": n,
            "dim": self.dim,
            "metric": self.metric,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "max_level": int(self.state[1]),
            "nodes_per_level": [int((lv >= l).sum()) for l in range(int(lv.max()) + 1)] if n else [],
            "mean_degree_l0": float(deg0.mean()) if n else 0.0,
            "graph_bytes": int(
                self.links0.nbytes
                + self.cnt0.nbytes
                + self.linksU.nbytes
                + self.cntU.nbytes
                + self.upper_off.nbytes
            ),
            "vector_bytes": int(self.X.nbytes + self.scales.nbytes),
        }

    def neighbors(self, label_or_id: int, level: int = 0, by_label: bool = False) -> np.ndarray:
        i = label_or_id
        if by_label:
            self._filter_mask([label_or_id])
            i = self._label_to_id[int(label_or_id)]
        if level > self.levels[i]:
            return np.empty(0, np.int32)
        lk, c = K.get_links(self._G, i, level)
        return lk[:c].copy()

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> None:
        path = Path(path)
        meta = {
            "format": 1,
            "dim": self.dim, "metric": self.metric, "M": self.M,
            "ef_construction": self.ef_construction, "ef": self.ef,
            "heuristic": self.heuristic, "keep_pruned": self.keep_pruned, "seed": self.seed, "n": self.n,
            "level_mult": self.mL, "quantize": self.quantize,
        }  # fmt: skip
        np.savez(
            path, meta=json.dumps(meta), X=self.X[: self.n], scales=self.scales, labels=self.labels[: self.n],
            levels=self.levels, links0=self.links0, cnt0=self.cnt0, upper_off=self.upper_off,
            linksU=self.linksU, cntU=self.cntU, state=self.state, rng=json.dumps(self._rng.bit_generator.state),
            deleted=self.deleted if self.deleted is not None else np.zeros(0, bool),
            rotation=self.rotation if self.rotation is not None else np.zeros(0, np.float32),
        )  # fmt: skip

    @classmethod
    def load(cls, path) -> HNSWIndex:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        idx = cls(
            meta["dim"], meta["metric"], meta["M"], meta["ef_construction"], meta["ef"],
            meta["heuristic"], meta["keep_pruned"], meta["seed"], meta.get("level_mult"), meta.get("quantize"),
        )  # fmt: skip
        for name in ("X", "labels", "levels", "links0", "cnt0", "upper_off", "linksU", "cntU", "state"):
            setattr(idx, name, np.ascontiguousarray(z[name]))
        idx.n = meta["n"]
        if idx.quantize:  # files from before per-vector scales hold one global scale
            old = np.full(idx.n, meta.get("scale", 1.0), np.float32)
            idx.scales = z["scales"].copy() if "scales" in z.files else old
        if "rotation" in z.files:
            idx.rotation = z["rotation"].copy() if z["rotation"].size else None
        if "deleted" in z.files and z["deleted"].size:
            idx.deleted = z["deleted"].copy()
        idx._rng.bit_generator.state = json.loads(str(z["rng"]))
        return idx


def pairwise_distances(Q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    """Exact distances (n_q, n_x) in the same convention as the index."""
    if metric == "l2":
        d = (Q * Q).sum(1)[:, None] - 2.0 * (Q @ X.T) + (X * X).sum(1)[None, :]
        return np.maximum(d, 0.0).astype(np.float32)
    return (1.0 - Q @ X.T).astype(np.float32)


class BruteForceIndex:
    """Exact search via BLAS matrix products, processed in query blocks."""

    def __init__(self, dim: int, metric: str = "l2"):
        if metric not in _METRICS:
            raise ValueError(f"unknown metric {metric!r}")
        self.dim, self.metric = dim, metric
        self.X = np.empty((0, dim), np.float32)
        self.labels = np.empty(0, np.int64)

    def __len__(self) -> int:
        return self.X.shape[0]

    def add_items(self, X, labels=None) -> None:
        X = _as_matrix(X, self.dim)
        if self.metric == "cosine":
            X = _normalise(X)
        if labels is None:
            labels = np.arange(len(self), len(self) + X.shape[0])
        self.X = np.concatenate([self.X, X])
        self.labels = np.concatenate([self.labels, np.asarray(labels, np.int64)])
        self._xx = (self.X * self.X).sum(1) if self.metric == "l2" else None

    def knn_query(self, Q, k: int = 10, block: int = 256):
        Q = _as_matrix(Q, self.dim)
        if self.metric == "cosine":
            Q = _normalise(Q)
        n = len(self)
        k_eff = min(k, n)
        ids = np.full((Q.shape[0], k), -1, np.int64)
        dist = np.full((Q.shape[0], k), np.inf, np.float32)
        if k_eff == 0:
            return ids, dist
        xx = self._xx
        for s in range(0, Q.shape[0], block):
            q = Q[s : s + block]
            if self.metric == "l2":
                d = xx[None, :] - 2.0 * (q @ self.X.T)  # |q|^2 is constant per row: add later
            else:
                d = -(q @ self.X.T)
            part = np.argpartition(d, k_eff - 1, axis=1)[:, :k_eff]
            pd = np.take_along_axis(d, part, axis=1)
            o = np.argsort(pd, axis=1)
            top = np.take_along_axis(part, o, axis=1)
            td = np.take_along_axis(pd, o, axis=1)
            if self.metric == "l2":
                td = np.maximum(td + (q * q).sum(1)[:, None], 0.0)
            else:
                td = 1.0 + td
            ids[s : s + block, :k_eff] = self.labels[top]
            dist[s : s + block, :k_eff] = td
        return ids, dist
