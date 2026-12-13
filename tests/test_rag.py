import numpy as np

from minihnsw.rag import DenseStore, HashingEmbedder, rrf


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(128)
    a = e(["Scope 1 emissions", "Kapsam 1 emisyonları", ""])
    assert a.shape == (3, 128)
    np.testing.assert_allclose(np.linalg.norm(a[:2], axis=1), 1, rtol=1e-5)
    np.testing.assert_array_equal(a, e(["Scope 1 emissions", "Kapsam 1 emisyonları", ""]))


def test_store_search_and_filter():
    texts = [f"report {d} page {p}: water withdrawal {p * 10} m3" for d in "abc" for p in range(30)]
    texts[17] = "Scope 1 direct GHG emissions were 5,309,000 tCO2e"
    meta = [{"doc": d, "page": p} for d in "abc" for p in range(30)]
    s = DenseStore(HashingEmbedder(256), M=8, ef_construction=64)
    s.add(texts, meta)
    hits = s.search("scope 1 GHG emissions tCO2e", k=3)
    assert hits[0].id == 17 and hits[0].metadata == {"doc": "a", "page": 17}
    hits = s.search("scope 1 GHG emissions tCO2e", k=5, where={"doc": "b"})
    assert len(hits) == 5 and all(h.metadata["doc"] == "b" for h in hits)
    hits = s.search("water", k=40, where=lambda m: m["doc"] == "c" and m["page"] < 3)
    assert sorted(h.metadata["page"] for h in hits) == [0, 1, 2]


def test_rrf():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [d for d, _ in fused][:2] == [1, 3]
    assert {d for d, _ in fused} == {1, 2, 3, 4}


def test_store_delete():
    texts = [f"doc {d} chunk {i} scope 1 emissions" for d in "ab" for i in range(40)]
    s = DenseStore(HashingEmbedder(128), M=8, ef_construction=32)
    s.add(texts, [{"doc": d} for d in "ab" for _ in range(40)])
    assert s.delete({"doc": "a"}) == 40
    hits = s.search("scope 1 emissions", k=10)
    assert hits and all(h.metadata["doc"] == "b" for h in hits)
