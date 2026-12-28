import json
from collections import deque

import numba
import numpy as np
import pytest

from minihnsw import BruteForceIndex, HNSWIndex, ReferenceHNSW, pairwise_distances, recall_at_k


def clustered(n, dim, n_clusters=20, seed=0, latent=8):
    """Gaussian blobs in a low-dimensional latent space, linearly embedded in ``dim``
    dimensions. Real embeddings look like this (low intrinsic dimension, clustered),
    and the clusters force the graph to build bridges. The cluster layout and the
    embedding are shared between seeds so queries come from the same distribution."""
    shared = np.random.default_rng(12345)
    centers = shared.standard_normal((n_clusters, latent)) * 4
    proj = shared.standard_normal((latent, dim)) / np.sqrt(latent)
    rng = np.random.default_rng(seed)
    Z = centers[rng.integers(0, n_clusters, n)] + rng.standard_normal((n, latent))
    return (Z @ proj + 0.05 * rng.standard_normal((n, dim))).astype(np.float32)


@pytest.fixture(scope="module")
def data():
    X = clustered(5000, 24, seed=0)
    Q = clustered(200, 24, seed=1)
    return X, Q


def exact(X, Q, k, metric):
    bf = BruteForceIndex(X.shape[1], metric)
    bf.add_items(X)
    return bf.knn_query(Q, k)


# ----------------------------------------------------------------- brute force
@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_brute_force_matches_full_sort(data, metric):
    X, Q = data
    ids, d = exact(X, Q, 10, metric)
    Xn, Qn = X, Q
    if metric == "cosine":
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    full = pairwise_distances(Qn, Xn, metric)
    ref = np.argsort(full, axis=1, kind="stable")[:, :10]
    assert recall_at_k(ids, ref) > 0.999
    np.testing.assert_allclose(d, np.take_along_axis(full, ids, axis=1), rtol=1e-3, atol=1e-2)


# ----------------------------------------------------------------- recall
@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_recall(data, metric):
    X, Q = data
    gt, _ = exact(X, Q, 10, metric)
    h = HNSWIndex(X.shape[1], metric, M=12, ef_construction=100)
    h.add_items(X)
    ids, d = h.knn_query(Q, 10, ef=100)
    # Maximum inner product is not a metric (no triangle inequality, a point is not its
    # own nearest neighbour), so the same graph search finds it harder. Known HNSW
    # weakness; see README.
    assert recall_at_k(ids, gt) > (0.93 if metric == "ip" else 0.97)
    assert np.all(np.diff(d, axis=1) >= -1e-5), "results must be sorted by distance"


def test_recall_grows_with_ef(data):
    X, Q = data
    gt, _ = exact(X, Q, 10, "l2")
    h = HNSWIndex(X.shape[1], M=8, ef_construction=40)
    h.add_items(X)
    r = [recall_at_k(h.knn_query(Q, 10, ef=ef)[0], gt) for ef in (10, 40, 160)]
    assert r[0] < r[2] and r[2] > 0.98


def test_distances_are_exact_for_returned_ids(data):
    X, Q = data
    h = HNSWIndex(X.shape[1], M=8, ef_construction=40)
    h.add_items(X)
    ids, d = h.knn_query(Q, 5)
    true = np.take_along_axis(pairwise_distances(Q, X, "l2"), ids, axis=1)
    np.testing.assert_allclose(d, true, rtol=1e-3, atol=1e-2)


# ----------------------------------------------------------------- the reference
def test_kernels_reproduce_reference_graph():
    """The Numba kernels and the readable Python version build the same graph,
    edge for edge, given the same seed. This is what lets the README point people at
    reference.py to understand the fast code."""
    X = clustered(800, 12, seed=4)
    for metric in ("l2", "cosine"):
        r = ReferenceHNSW(12, M=6, ef_construction=48, metric=metric, seed=9)
        r.add_items(X)
        h = HNSWIndex(12, metric, M=6, ef_construction=48, seed=9)
        h.add_items(X, parallel=False)
        assert list(h.levels) == r.levels
        assert int(h.state[0]) == r.entry
        for lvl in range(r.max_level + 1):
            for node, nb in r.links[lvl].items():
                assert set(h.neighbors(node, lvl).tolist()) == set(nb), (metric, lvl, node)


def test_reference_recall(data):
    X, Q = data
    X = X[:1500]
    gt, _ = exact(X, Q, 10, "l2")
    r = ReferenceHNSW(X.shape[1], M=8, ef_construction=64)
    r.add_items(X)
    ids = np.stack([r.knn_query(q, 10, ef=64)[0] for q in Q])
    assert recall_at_k(ids, gt) > 0.95


# ----------------------------------------------------------------- graph invariants
def test_graph_invariants(data):
    X, _ = data
    h = HNSWIndex(X.shape[1], M=8, ef_construction=64)
    h.add_items(X)
    n = len(h)
    for i in range(n):
        for lvl in range(h.levels[i] + 1):
            nb = h.neighbors(i, lvl)
            cap = h.M0 if lvl == 0 else h.M
            assert len(nb) <= cap
            assert i not in nb, "no self loops"
            assert len(set(nb.tolist())) == len(nb), "no duplicate edges"
            assert np.all((nb >= 0) & (nb < n))
            assert np.all(h.levels[nb] >= lvl), (
                "an edge on level l must point at a node that lives on level l"
            )
    assert h.levels[h.state[0]] == h.state[1] == h.levels.max()


def test_layer0_is_connected(data):
    X, _ = data
    h = HNSWIndex(X.shape[1], M=8, ef_construction=64)
    h.add_items(X)
    seen = np.zeros(len(h), bool)
    dq = deque([int(h.state[0])])
    seen[h.state[0]] = True
    while dq:
        for e in h.neighbors(dq.popleft()):
            if not seen[e]:
                seen[e] = True
                dq.append(int(e))
    assert seen.mean() > 0.999


def test_level_distribution_is_geometric():
    h = HNSWIndex(8, M=16)
    h.add_items(np.random.default_rng(0).standard_normal((40_000, 8)))
    frac = (h.levels >= 1).mean()
    assert abs(frac - 1 / 16) < 0.006  # P(level >= 1) = 1/M
    assert abs((h.levels >= 2).mean() - 1 / 256) < 0.0015


def test_deterministic_with_seed(data):
    X, Q = data
    a = HNSWIndex(X.shape[1], M=8, ef_construction=32, seed=5)
    b = HNSWIndex(X.shape[1], M=8, ef_construction=32, seed=5)
    a.add_items(X[:1000])
    b.add_items(X[:1000])
    np.testing.assert_array_equal(a.links0, b.links0)
    np.testing.assert_array_equal(a.knn_query(Q)[0], b.knn_query(Q)[0])


def test_simple_selection_still_works(data):
    X, Q = data
    gt, _ = exact(X, Q, 10, "l2")
    h = HNSWIndex(X.shape[1], M=12, ef_construction=100, heuristic=False)
    h.add_items(X)
    assert recall_at_k(h.knn_query(Q, 10, ef=100)[0], gt) > 0.9


# ----------------------------------------------------------------- API behaviour
def test_incremental_adds_and_labels(data):
    X, Q = data
    labels = np.arange(len(X)) * 7 + 3
    h = HNSWIndex(X.shape[1], M=12, ef_construction=100)
    h.add_items(X[:2000], labels[:2000])
    h.add_items(X[2000:], labels[2000:])
    gt, _ = exact(X, Q, 10, "l2")
    ids, _ = h.knn_query(Q, 10, ef=100)
    assert recall_at_k(ids, labels[gt]) > 0.97


def test_save_load_roundtrip(tmp_path, data):
    X, Q = data
    h = HNSWIndex(X.shape[1], "cosine", M=8, ef_construction=40)
    h.add_items(X[:2000])
    p = tmp_path / "idx.npz"
    h.save(p)
    g = HNSWIndex.load(p)
    for a, b in zip(h.knn_query(Q, 10), g.knn_query(Q, 10), strict=True):
        np.testing.assert_array_equal(a, b)
    # the loaded index keeps growing exactly like the original would
    h.add_items(X[2000:2500])
    g.add_items(X[2000:2500])
    np.testing.assert_array_equal(h.links0, g.links0)


def test_filtered_search(data):
    X, Q = data
    h = HNSWIndex(X.shape[1], M=12, ef_construction=100)
    h.add_items(X)
    rng = np.random.default_rng(0)
    for frac in (0.5, 0.1, 0.01):  # 0.01 takes the exact fallback path
        mask = rng.random(len(X)) < frac
        ids, _ = h.knn_query(Q, 10, ef=100, filter=mask)
        assert mask[ids[ids >= 0]].all()
        gt, _ = exact(X[mask], Q, 10, "l2")
        assert recall_at_k(ids, np.flatnonzero(mask)[gt]) > 0.9


def test_filter_by_label_list(data):
    X, Q = data
    h = HNSWIndex(X.shape[1])
    h.add_items(X[:500], labels=np.arange(500) + 1000)
    ids, _ = h.knn_query(Q[:3], 4, filter=[1000, 1001, 1002])
    assert set(ids.ravel()) <= {1000, 1001, 1002, -1}
    assert (ids == -1).sum() == 3  # 3 allowed points, k=4


def test_edge_cases():
    h = HNSWIndex(4)
    ids, d = h.knn_query(np.zeros(4), 3)
    assert ids.shape == (1, 3) and (ids == -1).all()
    h.add_items(np.eye(4))
    ids, d = h.knn_query(np.eye(4)[0], 10)
    assert ids[0, 0] == 0 and (ids[0, 4:] == -1).all() and np.isinf(d[0, 4:]).all()
    h.add_items(np.ones((1, 4)))  # single-row add
    assert len(h) == 5
    with pytest.raises(ValueError):
        h.add_items(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        HNSWIndex(4, metric="manhattan")


def test_duplicate_vectors():
    X = np.repeat(np.random.default_rng(0).standard_normal((50, 8)), 20, axis=0).astype(np.float32)
    h = HNSWIndex(8, M=8, ef_construction=64)
    h.add_items(X)
    _, d = h.knn_query(X[::20], 20, ef=200)
    assert np.isclose(d, 0, atol=1e-4).mean() > 0.95


# ----------------------------------------------------------------- parallel build
needs_threads = pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 2, reason="needs >= 2 Numba threads")


@needs_threads
def test_parallel_build_recall_and_invariants(data):
    X, Q = data
    gt, _ = exact(X, Q, 10, "l2")
    h = HNSWIndex(X.shape[1], M=12, ef_construction=100)
    h.add_items(X, parallel=True, serial_prefix=500, batch_frac=0.02)
    assert recall_at_k(h.knn_query(Q, 10, ef=100)[0], gt) > 0.97
    for i in range(len(h)):
        nb = h.neighbors(i)
        assert len(nb) <= h.M0 and i not in nb and len(set(nb.tolist())) == len(nb)


@needs_threads
def test_parallel_build_independent_of_thread_count(data):
    X, _ = data
    graphs = []
    for nt in (2, numba.config.NUMBA_NUM_THREADS):
        numba.set_num_threads(nt)
        h = HNSWIndex(X.shape[1], M=8, ef_construction=48)
        h.add_items(X[:3000], parallel=True, serial_prefix=300, batch_frac=0.05)
        graphs.append(h.links0.copy())
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    np.testing.assert_array_equal(graphs[0], graphs[1])


def test_mark_deleted(tmp_path, data):
    X, Q = data
    h = HNSWIndex(X.shape[1], M=12, ef_construction=100)
    h.add_items(X)
    before, _ = h.knn_query(Q, 10, ef=100)
    gone = np.unique(before[:, :3])
    assert h.mark_deleted(gone) == len(gone)
    after, _ = h.knn_query(Q, 10, ef=100)
    assert not np.isin(after, gone).any()
    keep = np.setdiff1d(np.arange(len(X)), gone)
    gt, _ = exact(X[keep], Q, 10, "l2")
    assert recall_at_k(after, keep[gt]) > 0.97
    # survives adds and save/load
    h.add_items(X[:10] + 0.001)
    assert not np.isin(h.knn_query(Q, 10)[0], gone).any()
    h.save(tmp_path / "d.npz")
    g = HNSWIndex.load(tmp_path / "d.npz")
    assert not np.isin(g.knn_query(Q, 10)[0], gone).any()


@pytest.mark.parametrize("metric,rotate", [("l2", True), ("cosine", True), ("cosine", False)])
def test_int8_quantization(tmp_path, data, metric, rotate):
    X, Q = data
    gt, gd = exact(X, Q, 10, metric)
    h = HNSWIndex(X.shape[1], metric, M=12, ef_construction=100, quantize="int8", rotate=rotate)
    h.add_items(X)
    assert h.X.dtype == np.int8 and h.stats()["vector_bytes"] == X.size + 4 * len(X)
    ids, d = h.knn_query(Q, 10, ef=100)
    # This test set has many near-ties (tight clusters + small noise), the worst case for
    # 8-bit codes; real-data numbers are in the README.
    assert recall_at_k(ids, gt) > 0.85
    np.testing.assert_allclose(d[:, 0], gd[:, 0], rtol=0.2, atol=0.1)  # distances in real units
    h.save(tmp_path / "q.npz")
    g = HNSWIndex.load(tmp_path / "q.npz")
    np.testing.assert_array_equal(g.knn_query(Q, 10, ef=100)[0], ids)
    # re-ranking with the float vectors recovers the quantisation loss
    ids_r, d_r = h.knn_query(Q, 10, ef=100, rerank=X, rerank_k=40)
    assert recall_at_k(ids_r, gt) > recall_at_k(ids, gt)
    np.testing.assert_allclose(d_r[:, 0], gd[:, 0], rtol=1e-3, atol=1e-3)
    # the exact-subset fallback dequantises too
    ids2, _ = h.knn_query(Q, 5, filter=np.arange(30))
    assert set(ids2.ravel()) <= set(range(30))


def test_int8_scale_is_per_vector(data):
    """One vector with a huge norm must not cost the others their resolution (with a
    single global scale it did: every other code collapsed towards 0)."""
    X, Q = data
    X = np.vstack([X, 1000 * X[:1]])
    h = HNSWIndex(X.shape[1], "l2", M=12, ef_construction=100, quantize="int8")
    h.add_items(X[-1:], labels=[len(X) - 1])
    h.add_items(X[:-1], labels=np.arange(len(X) - 1))
    assert (np.abs(h.X.astype(int)).max(axis=1) == 127).all()  # every row uses the full range
    decoded = h.X * h.scales[:, None]  # and keeps its length (X in insertion order)
    np.testing.assert_allclose(
        np.linalg.norm(decoded, axis=1), np.linalg.norm(X[h.labels], axis=1), rtol=1e-4
    )
    gt, _ = exact(X, Q, 10, "l2")
    assert recall_at_k(h.knn_query(Q, 10, ef=100)[0], gt) > 0.85


def test_int8_zero_vector():
    X = np.vstack([np.zeros(8), np.eye(8)]).astype(np.float32)
    h = HNSWIndex(8, "l2", M=4, quantize="int8")
    h.add_items(X)
    ids, d = h.knn_query(np.zeros(8), 1)
    assert ids[0, 0] == 0 and d[0, 0] == 0


def test_int8_loads_files_with_one_global_scale(tmp_path, data):
    """Indexes saved before per-vector scales have "scale" in meta and no "scales" array."""
    X, Q = data
    h = HNSWIndex(X.shape[1], "l2", M=12, quantize="int8")
    h.add_items(X)
    h.scales[:] = 0.25
    want = h.knn_query(Q, 10)
    h.save(tmp_path / "new.npz")
    z = dict(np.load(tmp_path / "new.npz"))
    del z["scales"]
    z["meta"] = json.dumps(json.loads(str(z["meta"])) | {"scale": 0.25})
    np.savez(tmp_path / "old.npz", **z)
    got = HNSWIndex.load(tmp_path / "old.npz").knn_query(Q, 10)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_allclose(got[1], want[1])
