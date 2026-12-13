"""Numba kernels: the same algorithm as ``reference.py``, on flat arrays.

Memory layout (N = number of nodes, M0 = 2*M):

* ``X``          (N, dim) float32, row-contiguous vectors (unit-normalised for cosine)
* ``links0``     (N, M0) int32, layer-0 adjacency, ``cnt0[i]`` entries used
* ``upper_off``  (N,) int64, row of node i's level-1 list in ``linksU`` (-1 if level 0)
* ``linksU``     (R, M) int32, levels >= 1; node i at level l uses row upper_off[i] + l - 1
* ``cntU``       (R,) int32

Only ~1/M of the nodes live above layer 0, so packing the upper layers into one pool
keeps memory at about N * M0 * 4 bytes for the graph instead of N * maxlevel * M * 4.

The graph tuple ``G = (links0, cnt0, upper_off, linksU, cntU)`` is passed around as one
argument. Heaps are hand-written binary heaps on parallel (dist, id) arrays, because
they are ~3x faster in Numba than ``heapq`` on lists of tuples.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

L2 = 0
IP = 1  # inner product distance 1 - <a, b>; cosine = IP on normalised vectors

_INF = np.float32(np.inf)


# --------------------------------------------------------------------- distances
@njit(inline="always", fastmath=True, cache=True)
def dist_vec(X, i, q, metric):
    s = np.float32(0.0)
    if metric == L2:
        for d in range(q.shape[0]):
            t = X[i, d] - q[d]
            s += t * t
        return s
    for d in range(q.shape[0]):
        s += X[i, d] * q[d]
    return np.float32(1.0) - s


# --------------------------------------------------------------------- min-heap
@njit(inline="always", cache=True)
def heap_push(hd, hi, n, d, i):
    j = n
    while j > 0:
        p = (j - 1) >> 1
        if hd[p] <= d:
            break
        hd[j] = hd[p]
        hi[j] = hi[p]
        j = p
    hd[j] = d
    hi[j] = i
    return n + 1


@njit(inline="always", cache=True)
def heap_pop(hd, hi, n):
    """Remove the root. Returns the new size."""
    n -= 1
    d = hd[n]
    i = hi[n]
    j = 0
    while True:
        c = 2 * j + 1
        if c >= n:
            break
        if c + 1 < n and hd[c + 1] < hd[c]:
            c += 1
        if hd[c] >= d:
            break
        hd[j] = hd[c]
        hi[j] = hi[c]
        j = c
    hd[j] = d
    hi[j] = i
    return n


# --------------------------------------------------------------------- graph access
@njit(inline="always", cache=True)
def get_links(G, node, level):
    links0, cnt0, upper_off, linksU, cntU = G
    if level == 0:
        return links0[node], cnt0[node]
    r = upper_off[node] + level - 1
    return linksU[r], cntU[r]


@njit(inline="always", cache=True)
def set_count(G, node, level, c):
    links0, cnt0, upper_off, linksU, cntU = G
    if level == 0:
        cnt0[node] = c
    else:
        cntU[upper_off[node] + level - 1] = c


@njit(inline="always", cache=True)
def next_tag(visited, tags, t):
    tg = tags[t] + np.uint32(1)
    if tg == 0:  # wrapped around after 2^32 searches: clear and restart
        visited[:] = 0
        tg = np.uint32(1)
    tags[t] = tg
    return tg


# --------------------------------------------------------------------- Algorithm 2
@njit(fastmath=True, cache=True)
def search_layer(X, q, ep, n_ep, ef, level, metric, G, visited, tag, cd, ci, rd, ri, allowed):
    """Best-first search on one layer. Results are left in (rd, ri) as a max-heap
    stored with negated distances; returns how many there are.

    ``allowed`` is a uint8 mask over node ids, or an empty array for "no filter".
    Filtered-out nodes are still walked through (they keep the graph connected) but
    never enter the result set.
    """
    filtered = allowed.shape[0] > 0
    nc = 0
    nr = 0
    for t in range(n_ep):
        e = ep[t]
        if visited[e] == tag:
            continue
        visited[e] = tag
        d = dist_vec(X, e, q, metric)
        nc = heap_push(cd, ci, nc, d, e)
        if not filtered or allowed[e]:
            nr = heap_push(rd, ri, nr, -d, e)
            if nr > ef:
                nr = heap_pop(rd, ri, nr)
    while nc > 0:
        dc = cd[0]
        c = ci[0]
        lower = -rd[0] if nr > 0 else _INF
        if dc > lower and (nr >= ef or not filtered):
            break
        nc = heap_pop(cd, ci, nc)
        lk, cnt = get_links(G, c, level)
        for j in range(cnt):
            e = lk[j]
            if visited[e] == tag:
                continue
            visited[e] = tag
            d = dist_vec(X, e, q, metric)
            lower = -rd[0] if nr > 0 else _INF
            if nr < ef or d < lower:
                nc = heap_push(cd, ci, nc, d, e)
                if not filtered or allowed[e]:
                    nr = heap_push(rd, ri, nr, -d, e)
                    if nr > ef:
                        nr = heap_pop(rd, ri, nr)
    return nr


@njit(cache=True)
def sorted_results(rd, ri, nr, out_d, out_i):
    """Copy the result max-heap into ascending (dist, id) arrays."""
    order = np.argsort(-rd[:nr])
    for t in range(nr):
        out_d[t] = -rd[order[t]]
        out_i[t] = ri[order[t]]


@njit(fastmath=True, cache=True)
def greedy_descent(X, q, cur, top_level, stop_level, metric, G):
    """ef=1 search from ``top_level`` down to ``stop_level + 1``: keep stepping to the
    closest neighbour until no neighbour is closer."""
    dcur = dist_vec(X, cur, q, metric)
    for lc in range(top_level, stop_level, -1):
        changed = True
        while changed:
            changed = False
            lk, cnt = get_links(G, cur, lc)
            for j in range(cnt):
                e = lk[j]
                d = dist_vec(X, e, q, metric)
                if d < dcur:
                    dcur = d
                    cur = e
                    changed = True
    return cur


# --------------------------------------------------------------------- Algorithm 4
@njit(fastmath=True, cache=True)
def select_heuristic(X, wd, wi, nw, M, metric, out, keep_pruned):
    """Keep e (closest first) only if it is closer to the query than to every
    neighbour already kept. Returns the number written to ``out``."""
    ns = 0
    for t in range(nw):
        if ns >= M:
            break
        e = wi[t]
        de = wd[t]
        good = True
        for s in range(ns):
            if dist_vec(X, e, X[out[s]], metric) <= de:
                good = False
                break
        if good:
            out[ns] = e
            ns += 1
    if keep_pruned and ns < M:
        for t in range(nw):
            if ns >= M:
                break
            e = wi[t]
            dup = False
            for s in range(ns):
                if out[s] == e:
                    dup = True
                    break
            if not dup:
                out[ns] = e
                ns += 1
    return ns


@njit(cache=True)
def select_simple(wd, wi, nw, M, out):
    """Algorithm 3: just the M closest. Used for the ablation."""
    ns = min(nw, M)
    for t in range(ns):
        out[t] = wi[t]
    return ns


# --------------------------------------------------------------------- Algorithm 1
@njit(fastmath=True, cache=True)
def insert(node, X, levels, G, state, M, M0, efc, metric, heuristic, keep_pruned, scr):
    visited, tags, cd, ci, rd, ri, wd, wi, ep, sel, td, ti = scr
    q = X[node]
    lvl = levels[node]
    entry = state[0]
    maxl = state[1]
    if entry < 0:
        state[0] = node
        state[1] = lvl
        return
    no_filter = np.empty(0, np.uint8)

    cur = greedy_descent(X, q, entry, maxl, lvl, metric, G)
    ep[0] = cur
    n_ep = 1
    for lc in range(min(lvl, maxl), -1, -1):
        tag = next_tag(visited, tags, 0)
        nr = search_layer(X, q, ep, n_ep, efc, lc, metric, G, visited, tag, cd, ci, rd, ri, no_filter)
        sorted_results(rd, ri, nr, wd, wi)
        if heuristic:
            ns = select_heuristic(X, wd, wi, nr, M, metric, sel, keep_pruned)
        else:
            ns = select_simple(wd, wi, nr, M, sel)
        lk, _ = get_links(G, node, lc)
        for s in range(ns):
            lk[s] = sel[s]
        set_count(G, node, lc, ns)

        mmax = M0 if lc == 0 else M
        for s in range(ns):
            e = sel[s]
            lk_e, cnt_e = get_links(G, e, lc)
            if cnt_e < mmax:
                lk_e[cnt_e] = node
                set_count(G, e, lc, cnt_e + 1)
                continue
            # Neighbour is full: re-select its list from old neighbours + new node.
            for t in range(cnt_e):
                ti[t] = lk_e[t]
                td[t] = dist_vec(X, lk_e[t], X[e], metric)
            ti[cnt_e] = node
            td[cnt_e] = dist_vec(X, node, X[e], metric)
            order = np.argsort(td[: cnt_e + 1])
            sd = td[: cnt_e + 1][order]
            si = ti[: cnt_e + 1][order]
            if heuristic:
                n2 = select_heuristic(X, sd, si, cnt_e + 1, mmax, metric, lk_e, keep_pruned)
            else:
                n2 = select_simple(sd, si, cnt_e + 1, mmax, lk_e)
            set_count(G, e, lc, n2)

        for t in range(nr):
            ep[t] = wi[t]
        n_ep = nr

    if lvl > maxl:
        state[0] = node
        state[1] = lvl


@njit(cache=True)
def build_range(start, end, X, levels, G, state, M, M0, efc, metric, heuristic, keep_pruned, scr):
    for node in range(start, end):
        insert(node, X, levels, G, state, M, M0, efc, metric, heuristic, keep_pruned, scr)


# --------------------------------------------------------------------- Algorithm 5
@njit(parallel=True, fastmath=True, cache=True)
def knn_batch(X, n, Q, k, ef, metric, G, entry, maxl, visited, tags, cand_cap, allowed):
    """Parallel batch query. ``visited`` is (n_threads, N) and ``tags`` (n_threads,):
    each thread owns a row, so threads never share mutable state (the graph is read-only)."""
    nq = Q.shape[0]
    nt = visited.shape[0]
    out_i = np.full((nq, k), -1, np.int64)
    out_d = np.full((nq, k), np.inf, np.float32)
    efs = max(ef, k)
    chunk = (nq + nt - 1) // nt
    for t in prange(nt):
        cd = np.empty(cand_cap, np.float32)
        ci = np.empty(cand_cap, np.int32)
        rd = np.empty(efs + 1, np.float32)
        ri = np.empty(efs + 1, np.int32)
        wd = np.empty(efs + 1, np.float32)
        wi = np.empty(efs + 1, np.int32)
        ep = np.empty(1, np.int32)
        vis = visited[t]
        for qi in range(t * chunk, min(nq, (t + 1) * chunk)):
            if entry < 0 or n == 0:
                continue
            q = Q[qi]
            ep[0] = greedy_descent(X, q, entry, maxl, 0, metric, G)
            tag = next_tag(vis, tags, t)
            nr = search_layer(X, q, ep, 1, efs, 0, metric, G, vis, tag, cd, ci, rd, ri, allowed)
            sorted_results(rd, ri, nr, wd, wi)
            for j in range(min(k, nr)):
                out_i[qi, j] = wi[j]
                out_d[qi, j] = wd[j]
    return out_i, out_d


@njit(parallel=True, fastmath=True, cache=True)
def brute_force_l2(X, Q, k):
    """Exact top-k by squared L2, parallel over queries (used for ground truth when
    no BLAS-friendly path is wanted)."""
    nq = Q.shape[0]
    out_i = np.empty((nq, k), np.int64)
    out_d = np.empty((nq, k), np.float32)
    for qi in prange(nq):
        d = np.empty(X.shape[0], np.float32)
        for i in range(X.shape[0]):
            d[i] = dist_vec(X, i, Q[qi], L2)
        idx = np.argpartition(d, k - 1)[:k]
        o = np.argsort(d[idx])
        for j in range(k):
            out_i[qi, j] = idx[o[j]]
            out_d[qi, j] = d[idx[o[j]]]
    return out_i, out_d
