"""The study's own search entry points must agree with the library they measure."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import hierarchy_study as hs

from minihnsw import HNSWIndex
from minihnsw import _kernels as K


def test_search_from_entry_point_matches_flat_knn_query():
    X, Q = hs.make_data(3000, 50, 8, seed=0, n_clusters=10, sep=5)
    h = HNSWIndex(8, level_mult=0.0)
    h.add_items(X)
    ids, _ = h.knn_query(Q, 10, ef=32)
    starts = np.full(len(Q), int(h.state[0]), np.int32)
    ids2, nd2 = hs.search_from(h.X, Q, 10, 32, K.L2, h._G, starts, 2)
    assert (ids == ids2).all()
    assert (nd2 == h.last_query_distance_evals).all()


def test_make_data_isometric_embedding():
    X, _ = hs.make_data(2000, 1, 4, seed=1, ambient=64)
    Y, _ = hs.make_data(2000, 1, 4, seed=1)
    d = lambda A: np.linalg.norm(A[:50, None] - A[None, :50], axis=-1)  # noqa: E731
    np.testing.assert_allclose(d(X), d(Y), atol=1e-4)


def test_cost_at_interpolates_and_reports_unreachable_recall():
    pts = [{"recall": 0.9, "dist_evals": 100.0}, {"recall": 1.0, "dist_evals": 400.0}]
    assert hs.cost_at(pts, 0.8) == 100.0
    assert abs(hs.cost_at(pts, 0.95) - 200.0) < 1e-6
    assert hs.cost_at(pts[:1], 0.95) is None


def test_intrinsic_dim_recovers_known_dimension():
    rng = np.random.default_rng(0)
    X = rng.random((20_000, 3)).astype(np.float32)
    d2 = np.sort(((X[:200, None] - X[None]) ** 2).sum(-1), axis=1)[:, 1:101]
    assert 2.5 < hs.intrinsic_dim(d2) < 3.3
