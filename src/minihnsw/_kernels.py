"""Numba kernels: the same algorithm as ``reference.py``, on flat arrays.

Memory layout (N = number of nodes, M0 = 2*M):

* ``X``          (N, dim) float32, row-contiguous vectors (unit-normalised for cosine),
                 or int8 codes
* ``S``          (N,) float32, one scale per int8 vector (empty for float32 storage)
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
def dist_vec(X, S, i, q, metric):
    """Distance from stored vector i to a float32 vector q.

    ``S`` is empty for float32 storage. For int8 storage, stored vector i is
    ``S[i] * X[i]``: one float32 scale per vector. For IP the scale factors out of the
    sum, so it costs one multiplication per distance.
    """
    si = S[i] if S.shape[0] > 0 else np.float32(1.0)
    s = np.float32(0.0)
    if metric == L2:
        for d in range(q.shape[0]):
            t = si * np.float32(X[i, d]) - q[d]
            s += t * t
        return s
    for d in range(q.shape[0]):
        s += np.float32(X[i, d]) * q[d]
    return np.float32(1.0) - si * s


@njit(inline="always", fastmath=True, cache=True)
def dist_ids(X, S, i, j, metric):
    """Distance between two stored vectors."""
    si = S[i] if S.shape[0] > 0 else np.float32(1.0)
    sj = S[j] if S.shape[0] > 0 else np.float32(1.0)
    s = np.float32(0.0)
    if metric == L2:
        for d in range(X.shape[1]):
            t = si * np.float32(X[i, d]) - sj * np.float32(X[j, d])
            s += t * t
        return s
    for d in range(X.shape[1]):
        s += np.float32(X[i, d]) * np.float32(X[j, d])
    return np.float32(1.0) - si * sj * s


@njit(cache=True)
def get_vector(X, S, i):
    """Stored vector i as float32 (decoded when the storage is int8)."""
    si = S[i] if S.shape[0] > 0 else np.float32(1.0)
    q = np.empty(X.shape[1], np.float32)
    for d in range(X.shape[1]):
        q[d] = si * np.float32(X[i, d])
    return q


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
    _, cnt0, upper_off, _, cntU = G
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
def search_layer(X, S, q, ep, n_ep, ef, level, metric, G, visited, tag, cd, ci, rd, ri, allowed, stats):
    """Best-first search on one layer. Results are left in (rd, ri) as a max-heap
    stored with negated distances; returns how many there are.

    ``allowed`` is a uint8 mask over node ids, or an empty array for "no filter".
    Filtered-out nodes are still walked through (they keep the graph connected) but
    never enter the result set. ``stats[0]`` counts distance evaluations.
    """
    filtered = allowed.shape[0] > 0
    nc = 0
    nr = 0
    for t in range(n_ep):
        e = ep[t]
        if visited[e] == tag:
            continue
        visited[e] = tag
        d = dist_vec(X, S, e, q, metric)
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
            d = dist_vec(X, S, e, q, metric)
            stats[0] += 1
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
def greedy_descent(X, S, q, cur, top_level, stop_level, metric, G, stats):
    """ef=1 search from ``top_level`` down to ``stop_level + 1``: keep stepping to the
    closest neighbour until no neighbour is closer."""
    dcur = dist_vec(X, S, cur, q, metric)
    for lc in range(top_level, stop_level, -1):
        changed = True
        while changed:
            changed = False
            lk, cnt = get_links(G, cur, lc)
            for j in range(cnt):
                e = lk[j]
                d = dist_vec(X, S, e, q, metric)
                stats[0] += 1
                if d < dcur:
                    dcur = d
                    cur = e
                    changed = True
    return cur


# --------------------------------------------------------------------- Algorithm 4
@njit(fastmath=True, cache=True)
def select_heuristic(X, S, wd, wi, nw, M, metric, out, keep_pruned):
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
            if dist_ids(X, S, e, out[s], metric) <= de:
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
def insert(node, X, S, levels, G, state, M, M0, efc, metric, heuristic, keep_pruned, scr):
    visited, tags, cd, ci, rd, ri, wd, wi, ep, sel, td, ti = scr
    q = get_vector(X, S, node)
    lvl = levels[node]
    entry = state[0]
    maxl = state[1]
    if entry < 0:
        state[0] = node
        state[1] = lvl
        return
    no_filter = np.empty(0, np.uint8)

    stats = np.zeros(1, np.int64)
    cur = greedy_descent(X, S, q, entry, maxl, lvl, metric, G, stats)
    ep[0] = cur
    n_ep = 1
    for lc in range(min(lvl, maxl), -1, -1):
        tag = next_tag(visited, tags, 0)
        nr = search_layer(X, S, q, ep, n_ep, efc, lc, metric, G, visited, tag, cd, ci, rd, ri, no_filter, stats)  # fmt: skip
        sorted_results(rd, ri, nr, wd, wi)
        if heuristic:
            ns = select_heuristic(X, S, wd, wi, nr, M, metric, sel, keep_pruned)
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
                td[t] = dist_ids(X, S, lk_e[t], e, metric)
            ti[cnt_e] = node
            td[cnt_e] = dist_ids(X, S, node, e, metric)
            order = np.argsort(td[: cnt_e + 1])
            sd = td[: cnt_e + 1][order]
            si = ti[: cnt_e + 1][order]
            if heuristic:
                n2 = select_heuristic(X, S, sd, si, cnt_e + 1, mmax, metric, lk_e, keep_pruned)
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
def build_range(start, end, X, S, levels, G, state, M, M0, efc, metric, heuristic, keep_pruned, scr):
    for node in range(start, end):
        insert(node, X, S, levels, G, state, M, M0, efc, metric, heuristic, keep_pruned, scr)


# --------------------------------------------------------------------- Algorithm 5
@njit(parallel=True, fastmath=True, cache=True)
def knn_batch(X, S, n, Q, k, ef, metric, G, entry, maxl, visited, tags, cand_cap, allowed):
    """Parallel batch query. ``visited`` is (n_threads, N) and ``tags`` (n_threads,):
    each thread owns a row, so threads never share mutable state (the graph is read-only)."""
    nq = Q.shape[0]
    nt = visited.shape[0]
    out_i = np.full((nq, k), -1, np.int64)
    out_d = np.full((nq, k), np.inf, np.float32)
    out_nd = np.zeros(nq, np.int64)  # distance evaluations per query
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
        stats = np.zeros(1, np.int64)
        vis = visited[t]
        for qi in range(t * chunk, min(nq, (t + 1) * chunk)):
            if entry < 0 or n == 0:
                continue
            q = Q[qi]
            stats[0] = 1  # the entry point
            ep[0] = greedy_descent(X, S, q, entry, maxl, 0, metric, G, stats)
            tag = next_tag(vis, tags, t)
            nr = search_layer(X, S, q, ep, 1, efs, 0, metric, G, vis, tag, cd, ci, rd, ri, allowed, stats)
            out_nd[qi] = stats[0]
            sorted_results(rd, ri, nr, wd, wi)
            for j in range(min(k, nr)):
                out_i[qi, j] = wi[j]
                out_d[qi, j] = wd[j]
    return out_i, out_d, out_nd


@njit(parallel=True, fastmath=True, cache=True)
def brute_force_l2(X, S, Q, k):
    """Exact top-k by squared L2, parallel over queries (used for ground truth when
    no BLAS-friendly path is wanted)."""
    nq = Q.shape[0]
    out_i = np.empty((nq, k), np.int64)
    out_d = np.empty((nq, k), np.float32)
    for qi in prange(nq):
        d = np.empty(X.shape[0], np.float32)
        for i in range(X.shape[0]):
            d[i] = dist_vec(X, S, i, Q[qi], L2)
        idx = np.argpartition(d, k - 1)[:k]
        o = np.argsort(d[idx])
        for j in range(k):
            out_i[qi, j] = idx[o[j]]
            out_d[qi, j] = d[idx[o[j]]]
    return out_i, out_d


# --------------------------------------------------------------------- parallel build
@njit(fastmath=True, cache=True)
def connect_node(node, b, X, S, levels, G, entry, maxl, M, efc, metric, heuristic, keep_pruned, vis, tags, t,
                 cd, ci, rd, ri, wd, wi, ep, sel, nodes, intra_i, intra_d, md, mi):  # fmt: skip
    """Search the graph for ``node`` and write its own neighbour lists (no back-links).

    ``intra_i/intra_d[b]`` are the node's exact nearest neighbours *inside its own
    batch* (empty when the batch has one node). They are merged into the candidate list
    before neighbour selection, so batch members can link to each other even though
    the graph search cannot see them yet.
    """
    no_filter = np.empty(0, np.uint8)
    q = get_vector(X, S, node)
    lvl = levels[node]
    stats = np.zeros(1, np.int64)
    ep[0] = greedy_descent(X, S, q, entry, maxl, lvl, metric, G, stats)
    n_ep = 1
    kk = intra_i.shape[1]
    for lc in range(min(lvl, maxl), -1, -1):
        tag = next_tag(vis, tags, t)
        nr = search_layer(X, S, q, ep, n_ep, efc, lc, metric, G, vis, tag, cd, ci, rd, ri, no_filter, stats)
        sorted_results(rd, ri, nr, wd, wi)
        # merge graph candidates with in-batch candidates that live on this level
        nm = 0
        for j in range(nr):
            md[nm] = wd[j]
            mi[nm] = wi[j]
            nm += 1
        for j in range(kk):
            o = intra_i[b, j]
            if o < 0:
                break
            other = nodes[o]
            if levels[other] >= lc:
                md[nm] = intra_d[b, j]
                mi[nm] = other
                nm += 1
        if nm > nr:
            order = np.argsort(md[:nm], kind="mergesort")
            sd = md[:nm][order]
            si = mi[:nm][order]
        else:
            sd = md[:nm]
            si = mi[:nm]
        if heuristic:
            ns = select_heuristic(X, S, sd, si, nm, M, metric, sel, keep_pruned)
        else:
            ns = select_simple(sd, si, nm, M, sel)
        lk, _ = get_links(G, node, lc)
        for s in range(ns):
            lk[s] = sel[s]
        set_count(G, node, lc, ns)
        for j in range(nr):
            ep[j] = wi[j]
        n_ep = nr


@njit(parallel=True, fastmath=True, cache=True)
def batch_knn(nodes, X, S, metric, kk):
    """Exact kk nearest neighbours of every batch node among the other batch nodes
    (indices into ``nodes``; -1 padded)."""
    nb = nodes.shape[0]
    kk = min(kk, nb - 1)
    out_i = np.full((nb, max(kk, 0)), -1, np.int64)
    out_d = np.full((nb, max(kk, 0)), np.inf, np.float32)
    if kk <= 0:
        return out_i, out_d
    for a in prange(nb):
        d = np.empty(nb, np.float32)
        for c in range(nb):
            d[c] = dist_ids(X, S, nodes[c], nodes[a], metric)
        d[a] = np.inf
        idx = np.argpartition(d, kk - 1)[:kk]
        o = np.argsort(d[idx])
        for j in range(kk):
            out_i[a, j] = idx[o[j]]
            out_d[a, j] = d[idx[o[j]]]
    return out_i, out_d


@njit(parallel=True, cache=True)
def batch_connect(nodes, X, S, levels, links0, cnt0, upper_off, linksU, cntU, entry, maxl, M, efc, metric,
                  heuristic, keep_pruned, visited, tags, cap, intra_i, intra_d):  # fmt: skip
    """Phase 1 of a batched insert, in parallel: every node in ``nodes`` searches the
    *current* graph and picks its own neighbours. Nothing points at the new nodes yet,
    so no search can reach them, and each thread only writes its own node's rows: no
    locks are needed. Batch members cannot find each other through the graph, so their
    exact in-batch neighbours (``batch_knn``) are added to the candidates.

    The per-node work lives in a separate non-parallel function on purpose: written
    inline in the prange body, Numba's parfor pass silently dropped the writes into the
    adjacency arrays (recall collapsed to that of the serial prefix).
    """
    G = (links0, cnt0, upper_off, linksU, cntU)
    nb = nodes.shape[0]
    nt = visited.shape[0]
    chunk = (nb + nt - 1) // nt
    kk = intra_i.shape[1]
    for t in prange(nt):
        cd = np.empty(cap, np.float32)
        ci = np.empty(cap, np.int32)
        rd = np.empty(efc + 1, np.float32)
        ri = np.empty(efc + 1, np.int32)
        wd = np.empty(efc + 1, np.float32)
        wi = np.empty(efc + 1, np.int32)
        ep = np.empty(efc + 1, np.int32)
        sel = np.empty(M + 1, np.int32)
        md = np.empty(efc + kk + 1, np.float32)
        mi = np.empty(efc + kk + 1, np.int32)
        for b in range(t * chunk, min(nb, (t + 1) * chunk)):
            connect_node(nodes[b], b, X, S, levels, G, entry, maxl, M, efc, metric, heuristic, keep_pruned,
                         visited[t], tags, t, cd, ci, rd, ri, wd, wi, ep, sel, nodes, intra_i, intra_d, md, mi)  # fmt: skip


@njit(parallel=True, cache=True)
def batch_backlink(
    nodes, X, S, levels, links0, cnt0, upper_off, linksU, cntU, maxl, M, M0, metric, heuristic, keep_pruned
):
    """Phase 2: add the reverse edges. Edges are grouped by (level, target) and each
    group is handled by one thread, which appends the new sources to the target's list
    and, if it overflows, re-runs the heuristic once over old + new neighbours. Targets
    are disjoint across groups, so again no locks. Stable sort keeps the result
    independent of the thread count."""
    G = (links0, cnt0, upper_off, linksU, cntU)
    nb = nodes.shape[0]
    n_pairs = 0
    for b in range(nb):
        node = nodes[b]
        for lc in range(min(levels[node], maxl) + 1):
            _, c = get_links(G, node, lc)
            n_pairs += c
    key = np.empty(n_pairs, np.int64)
    src = np.empty(n_pairs, np.int32)
    p = 0
    N = np.int64(X.shape[0])
    for b in range(nb):
        node = nodes[b]
        for lc in range(min(levels[node], maxl) + 1):
            lk, c = get_links(G, node, lc)
            for j in range(c):
                key[p] = lc * N + lk[j]
                src[p] = node
                p += 1
    order = np.argsort(key, kind="mergesort")
    key = key[order]
    src = src[order]
    # group boundaries
    n_groups = 0
    for i in range(n_pairs):
        if i == 0 or key[i] != key[i - 1]:
            n_groups += 1
    starts = np.empty(n_groups + 1, np.int64)
    g = 0
    for i in range(n_pairs):
        if i == 0 or key[i] != key[i - 1]:
            starts[g] = i
            g += 1
    starts[n_groups] = n_pairs

    for gi in prange(n_groups):
        backlink_group(
            key[starts[gi]], src[starts[gi] : starts[gi + 1]], N, X, S, G, M, M0, metric, heuristic, keep_pruned,
        )  # fmt: skip


@njit(fastmath=True, cache=True)
def backlink_group(k, srcs, N, X, S, G, M, M0, metric, heuristic, keep_pruned):
    """Append ``srcs`` to the list of target node e on level lc (encoded in k); if the
    list overflows, re-select it with the heuristic over old + new neighbours. Sources
    already in the list (two batch members that picked each other) are skipped."""
    lc = k // N
    e = np.int32(k - lc * N)
    mmax = M0 if lc == 0 else M
    lk_e, cnt_e = get_links(G, e, lc)
    new = np.empty(srcs.shape[0], np.int32)
    m = 0
    for j in range(srcs.shape[0]):
        dup = False
        for r in range(cnt_e):
            if lk_e[r] == srcs[j]:
                dup = True
                break
        if not dup:
            new[m] = srcs[j]
            m += 1
    srcs = new[:m]
    if cnt_e + m <= mmax:
        for j in range(m):
            lk_e[cnt_e + j] = srcs[j]
        set_count(G, e, lc, cnt_e + m)
        return
    tot = cnt_e + m
    td = np.empty(tot, np.float32)
    ti = np.empty(tot, np.int32)
    for j in range(cnt_e):
        ti[j] = lk_e[j]
    for j in range(m):
        ti[cnt_e + j] = srcs[j]
    for j in range(tot):
        td[j] = dist_ids(X, S, ti[j], e, metric)
    o = np.argsort(td, kind="mergesort")
    sd = td[o]
    si = ti[o]
    if heuristic:
        n2 = select_heuristic(X, S, sd, si, tot, mmax, metric, lk_e, keep_pruned)
    else:
        n2 = select_simple(sd, si, tot, mmax, lk_e)
    set_count(G, e, lc, n2)
