"""Readable pure-Python HNSW, written to be read next to the paper.

Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using
Hierarchical Navigable Small World graphs" (TPAMI 2018), Algorithms 1-5.

This version is slow (a few thousand inserts per second at best) and exists for two
reasons: it is the specification that the fast Numba kernels in ``_kernels.py`` are
tested against, and it is the version a human should read first. Every function here
has a counterpart with the same name in ``_kernels.py``.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


class ReferenceHNSW:
    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        metric: str = "l2",
        seed: int = 0,
        extend_candidates: bool = False,
        keep_pruned: bool = False,
    ):
        if metric not in ("l2", "ip", "cosine"):
            raise ValueError(f"unknown metric {metric!r}")
        self.dim = dim
        self.M = M
        self.M0 = 2 * M  # layer 0 is denser: the paper recommends Mmax0 = 2*M
        self.ef_construction = max(ef_construction, M)
        self.metric = metric
        self.mL = 1.0 / math.log(M)  # level multiplier, the "optimal" choice from the paper
        self.rng = np.random.default_rng(seed)
        self.extend_candidates = extend_candidates
        self.keep_pruned = keep_pruned

        self.vectors: list[np.ndarray] = []
        self.levels: list[int] = []
        # links[level][node] -> list of neighbour ids. Upper levels only hold the nodes
        # that reach them, so they are dicts.
        self.links: list[dict[int, list[int]]] = []
        self.entry: int = -1
        self.max_level: int = -1

    # ------------------------------------------------------------------ distances
    def _prep(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32)
        if self.metric == "cosine":
            n = np.linalg.norm(v)
            v = v / n if n > 0 else v
        return v

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.metric == "l2":
            d = a - b
            return float(d @ d)  # squared L2: same ordering, no sqrt
        return 1.0 - float(a @ b)

    # ------------------------------------------------------------------ level draw
    def random_level(self) -> int:
        # P(level >= l) = exp(-l / mL) = M^-l: each level keeps ~1/M of the one below.
        u = 1.0 - self.rng.random()  # in (0, 1], so log is finite
        return int(-math.log(u) * self.mL)

    # ------------------------------------------------------------------ Algorithm 2
    def search_layer(self, q: np.ndarray, entry_points: list[int], ef: int, level: int):
        """Best-first search on one layer. Returns [(dist, id)] sorted ascending.

        ``candidates`` is a min-heap of nodes still to expand; ``results`` is a max-heap
        (negated distances) of the ef best nodes seen. Stop when the closest unexpanded
        candidate is farther than the worst kept result: nothing reachable through it
        can improve the result set (greedy, which is where the "approximate" comes from).
        """
        visited = set(entry_points)
        candidates = []
        results = []
        for ep in entry_points:
            d = self._dist(q, self.vectors[ep])
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(results, (-d, ep))
        while len(results) > ef:
            heapq.heappop(results)

        layer = self.links[level]
        while candidates:
            d_c, c = heapq.heappop(candidates)
            if d_c > -results[0][0]:
                break
            for e in layer[c]:
                if e in visited:
                    continue
                visited.add(e)
                d_e = self._dist(q, self.vectors[e])
                if len(results) < ef or d_e < -results[0][0]:
                    heapq.heappush(candidates, (d_e, e))
                    heapq.heappush(results, (-d_e, e))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-nd, i) for nd, i in results)

    # ------------------------------------------------------------------ Algorithm 4
    def select_neighbors(self, q: np.ndarray, candidates: list[tuple[float, int]], M: int, level: int):
        """Heuristic neighbour selection.

        Walk candidates from closest to farthest and keep ``e`` only if it is closer to
        the query than to every neighbour already kept. This drops neighbours that sit
        "behind" a kept one and keeps edges pointing in diverse directions, which is what
        lets the graph bridge clusters. (Algorithm 3, plain "take the M closest", is the
        ablation in bench/ablation.py.)
        """
        work = sorted(candidates)
        if self.extend_candidates:
            seen = {i for _, i in work}
            for _, i in list(work):
                for e in self.links[level].get(i, []):
                    if e not in seen:
                        seen.add(e)
                        work.append((self._dist(q, self.vectors[e]), e))
            work.sort()

        selected: list[tuple[float, int]] = []
        pruned: list[tuple[float, int]] = []
        for d_e, e in work:
            if len(selected) >= M:
                break
            v_e = self.vectors[e]
            if all(d_e < self._dist(v_e, self.vectors[r]) for _, r in selected):
                selected.append((d_e, e))
            else:
                pruned.append((d_e, e))
        if self.keep_pruned:
            for p in pruned:
                if len(selected) >= M:
                    break
                selected.append(p)
        return [i for _, i in selected]

    # ------------------------------------------------------------------ Algorithm 1
    def add(self, v: np.ndarray) -> int:
        q = self._prep(v)
        idx = len(self.vectors)
        self.vectors.append(q)
        lvl = self.random_level()
        self.levels.append(lvl)
        while len(self.links) <= lvl:
            self.links.append({})
        for lc in range(lvl + 1):
            self.links[lc][idx] = []

        if self.entry < 0:
            self.entry, self.max_level = idx, lvl
            return idx

        # Phase 1: greedy descent (ef=1) through the levels above the new node's level.
        ep = [self.entry]
        for lc in range(self.max_level, lvl, -1):
            ep = [self.search_layer(q, ep, 1, lc)[0][1]]

        # Phase 2: on each level the node lives on, find ef_construction candidates,
        # pick M of them with the heuristic, and link both ways.
        for lc in range(min(lvl, self.max_level), -1, -1):
            W = self.search_layer(q, ep, self.ef_construction, lc)
            neigh = self.select_neighbors(q, W, self.M, lc)
            self.links[lc][idx] = list(neigh)
            m_max = self.M0 if lc == 0 else self.M
            for e in neigh:
                conn = self.links[lc][e]
                conn.append(idx)
                if len(conn) > m_max:  # shrink the neighbour's list with the same heuristic
                    v_e = self.vectors[e]
                    cand = [(self._dist(v_e, self.vectors[c]), c) for c in conn]
                    self.links[lc][e] = self.select_neighbors(v_e, cand, m_max, lc)
            ep = [i for _, i in W]

        if lvl > self.max_level:
            self.entry, self.max_level = idx, lvl
        return idx

    def add_items(self, X: np.ndarray) -> None:
        for v in np.asarray(X):
            self.add(v)

    # ------------------------------------------------------------------ Algorithm 5
    def knn_query(self, v: np.ndarray, k: int = 10, ef: int = 50) -> tuple[np.ndarray, np.ndarray]:
        if self.entry < 0:
            return np.empty(0, np.int64), np.empty(0, np.float32)
        q = self._prep(v)
        ep = [self.entry]
        for lc in range(self.max_level, 0, -1):
            ep = [self.search_layer(q, ep, 1, lc)[0][1]]
        W = self.search_layer(q, ep, max(ef, k), 0)[:k]
        return np.array([i for _, i in W], np.int64), np.array([d for d, _ in W], np.float32)
