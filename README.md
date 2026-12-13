# minihnsw: HNSW vector search, written from scratch

[![CI](https://github.com/onur-ortac/hnsw-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/onur-ortac/hnsw-from-scratch/actions/workflows/ci.yml)

An implementation of **Hierarchical Navigable Small World** graphs (Malkov & Yashunin,
TPAMI 2018), the approximate nearest-neighbour index inside most vector databases,
in about 1,000 lines of Python + Numba (plus a 200-line readable reference). No C++,
no wrappers around an existing library.

**Headline (SIFT1M, 1,000,000 × 128-d, 4 vCPU cloud VM):** 96.2% recall@10 at
**26,100 queries/s**, which is **71× faster than exact search with faiss' BLAS brute
force** (367 QPS) and **270× faster than NumPy brute force** (96 QPS). On the same
machine, the same parameters give the same recall/speed curve as hnswlib and faiss
HNSW (C++).

![SIFT1M recall vs QPS](docs/recall_qps_sift1m_serialbuild.png)

<!-- RESULTS_TABLE -->

## Why I built it

I wanted to understand the data structure under the retrieval step of my own RAG
project, [Greenwashing Radar](https://github.com/onur-ortac/greenwashing-radar), well
enough to write it, test it against an exact answer, and measure it honestly. The
package ends with the piece that project needs: a dense store with per-document
filtering (`minihnsw.rag`), evaluated on Radar's 54 real sustainability reports below.

## What is in here

| File | What it is |
|---|---|
| `src/minihnsw/reference.py` | The algorithm as readable pure Python, one function per algorithm in the paper. Start here. |
| `src/minihnsw/_kernels.py` | The same functions on flat arrays, compiled with Numba: hand-written heaps, visited-tag arrays, packed upper layers, lock-free parallel build and query. |
| `src/minihnsw/index.py` | `HNSWIndex` / `BruteForceIndex` API: labels, filters, save/load, stats. |
| `src/minihnsw/rag.py` | `DenseStore` (texts + metadata + filtered search), RRF fusion, embedders. |
| `bench/` | ann-benchmarks runner, ablations, the Radar retrieval study, plots. |
| `docs/NASIL_CALISIR.md` | Walkthrough of every function (Turkish). |

The fast kernels and the readable reference **build the identical graph, edge for
edge**, given the same seed (`tests/test_hnsw.py::test_kernels_reproduce_reference_graph`).
That test is what makes the 200-line reference a trustworthy explanation of the fast code.

```python
import numpy as np
from minihnsw import HNSWIndex

X = np.random.rand(100_000, 64).astype("float32")
index = HNSWIndex(dim=64, metric="cosine", M=16, ef_construction=200)
index.add_items(X)                       # parallel, lock-free batched insert
labels, dists = index.knn_query(X[:5], k=10, ef=64)
labels, dists = index.knn_query(X[:5], k=10, filter=np.arange(1000))  # only these labels
index.save("index.npz"); index = HNSWIndex.load("index.npz")
```

## How it works (short)

* Every vector is a node linked to ≤ M near neighbours (2M on layer 0). Search is a
  best-first walk: keep the `ef` best nodes seen, expand the closest unexpanded one,
  stop when it is farther than the worst kept result.
* Each node also gets a random level, P(level ≥ l) = M^-l, so every layer holds ~1/M
  of the one below (on SIFT1M: 1,000,000 / 62,675 / 4,005 / 270 / 15 / 1). A query
  descends greedily through the sparse upper layers (long jumps) and searches
  carefully only on layer 0. It is a skip list made of graphs.
* Neighbour selection is the paper's heuristic: a candidate is kept only if it is
  closer to the new node than to every neighbour already kept. Edges spread out in
  different directions instead of clumping, which keeps clusters connected.

### Engineering choices

* **Visited set without clearing.** Each search gets a new 32-bit tag; a node is
  visited iff `visited[i] == tag`. Clearing a 1M-entry array per query would cost
  more than the search itself.
* **Packed upper layers.** Only ~6% of nodes live above layer 0, so their lists share
  one pool addressed by `upper_off[i] + level - 1`. Graph memory for SIFT1M: 145 MB
  (vectors: 512 MB).
* **Lock-free parallel build.** Numba has no per-node locks, so insertion is batched:
  (1) every node of a batch searches the current graph in parallel and writes only
  its own lists (nothing points at it yet, so no reader can see a half-written list);
  (2) reverse edges are grouped by target node and each group is handled by one
  thread. Batch members cannot see each other through the graph, so their exact
  in-batch nearest neighbours are added to the candidates. Batches are 0.2% of the
  index. The result is independent of the number of threads (tested).
* **Parallel queries** split the batch across threads; each thread owns a row of the
  visited-tag matrix, and the graph is read-only.
* **Filtered search** walks through filtered-out nodes (they keep the graph
  connected) but never returns them. When the filter keeps < 2% of the points, the
  subset is scanned exactly instead (see "What failed").

<!-- ABLATION -->

<!-- RADAR -->

<!-- FAILED -->

## Reproduce

```bash
pip install -e ".[dev,bench]"
pytest -q                                            # 26 tests, ~1 min
curl -O http://ann-benchmarks.com/sift-128-euclidean.hdf5
python bench/run_ann.py --data sift-128-euclidean.hdf5 --out results/sift1m.json
python bench/ablation.py --synthetic --out results/ablation_clustered.json
python bench/plots.py results/sift1m.json --outdir docs
```

All numbers in this README come from `results/*.json`, produced by those scripts on a
4-vCPU / 16 GB cloud VM (Python 3.13, Numba 0.68, hnswlib 0.8.0, faiss-cpu 1.16.1).

## References

* Y. A. Malkov, D. A. Yashunin. *Efficient and robust approximate nearest neighbor
  search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 42(4), 2020
  (arXiv:1603.09320).
* M. Aumüller, E. Bernhardsson, A. Faithfull. *ANN-Benchmarks.* (datasets and protocol)
* hnswlib and faiss were used only as baselines in `bench/`; no code was taken from them.

## License

MIT
