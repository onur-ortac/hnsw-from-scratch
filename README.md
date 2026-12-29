# minihnsw: HNSW vector search, written from scratch

[![CI](https://github.com/onur-ortac/hnsw-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/onur-ortac/hnsw-from-scratch/actions/workflows/ci.yml)

**The vector search index inside most vector databases (HNSW), written from scratch in about 1,000
lines of Python + Numba, on the same recall/speed curve as the C++ libraries hnswlib and faiss.**

![SIFT1M recall vs QPS](docs/recall_qps_sift1m.png)

- **Speed:** 96.3% recall@10 at **~24,000 queries/s** on 1M vectors (SIFT1M, 4-vCPU cloud VM),
  **65× faster** than faiss' exact search. On the harder GloVe data the gain is 8× at 95% recall.
- **Memory:** int8 storage cuts the vectors from 512 MB to 132 MB, and re-ranking keeps recall at 96.2%.
- **Readable:** follows [Malkov & Yashunin](https://arxiv.org/abs/1603.09320); a
  [200-line pure Python version](src/minihnsw/reference.py) builds the identical graph, edge for
  edge, and a test enforces it.

[How it works](#how-it-works-short) · [Ablations](#which-parts-matter-ablations) · [Use in a real RAG system](#does-it-help-a-real-rag-system-greenwashing-radar-51-real-reports) · [What failed](#what-failed-and-what-i-learned-from-it) · [Reproduce](#reproduce)

### Results

SIFT1M (L2) and GloVe-100 (cosine, first 1M vectors), M=16, efConstruction=200,
10,000 queries, 4 threads, same VM. QPS = batch throughput; latency = one query at a
time on one thread (median). Full sweeps in `results/`.

| SIFT1M | build | ef | recall@10 | QPS | latency p50 |
|---|---|---|---|---|---|
| **minihnsw** (parallel build) | 107-130 s | 64 | 0.963 | 23,857 | 0.20 ms |
| minihnsw (serial build) | 426 s (1 thread) | 64 | 0.962 | 26,104 | 0.20 ms |
| hnswlib 0.8.0 | 140 s | 64 | 0.963 | 20,367 | 0.23 ms |
| faiss 1.16.1 HNSWFlat | 129 s | 64 | 0.968 | 17,393 | 0.27 ms |
| faiss IndexFlatL2 (exact) | - | - | 0.999* | 367 | - |
| NumPy brute force (exact) | - | - | 0.999* | 96 | 13-240 ms† |

| GloVe-100, 1M | build | ef | recall@10 | QPS |
|---|---|---|---|---|
| **minihnsw** | 158 s | 512 | 0.929 | 2,937 |
| hnswlib | 154 s | 512 | 0.929 | 3,280 |
| faiss HNSWFlat | 158 s | 512 | 0.925 | 2,491 |
| faiss IndexFlatIP (exact) | - | - | 1.000 | 474 |

\* Exact search in float32 disagrees with the dataset's published ground truth on
0.07% of neighbours (ties and rounding at the 10th place). For GloVe the ground
truth of the 1M subset is computed with NumPy.

† The NumPy single-query latency varied a lot between runs on this shared VM: 240 ms in the
run that gave 96 QPS, 13-14 ms in three later runs. Treat it as an order of magnitude.

GloVe needs a denser graph to pass 95%. With M=48, efConstruction=400:

| GloVe-100, 1M, M=48 | build | ef | recall@10 | QPS |
|---|---|---|---|---|
| **minihnsw** | 559 s | 192 | 0.950 | 3,975 |
| hnswlib | 537 s | 192 | 0.950 | 3,275 |

That is 8.4× the exact faiss scan at 95% recall: much less than SIFT's 65×, which is
the honest size of the win on hard data.

![GloVe recall vs QPS](docs/recall_qps_glove1m.png)

A note on "faster than C++": the pip wheels of hnswlib and faiss are generic builds,
while Numba compiles for the exact CPU it runs on, and the QPS differences between the
three are within run-to-run noise on a shared cloud VM. The claim this table supports
is "same curve as the reference implementations", not "beats them".


## Why I built it

I wanted to understand the data structure under the retrieval step of my own RAG
project, [Greenwashing Radar](https://github.com/onur-ortac/greenwashing-radar), well
enough to write it, test it against an exact answer, and measure it honestly. The
package ends with the piece that project needs: a dense store with per-document
filtering (`minihnsw.rag`), evaluated on 51 of Radar's real sustainability reports below.

## What is in here

| File | What it is |
|---|---|
| `src/minihnsw/reference.py` | The algorithm as readable pure Python, one function per algorithm in the paper. Start here. |
| `src/minihnsw/_kernels.py` | The same functions on flat arrays, compiled with Numba: hand-written heaps, visited-tag arrays, packed upper layers, lock-free parallel build and query. |
| `src/minihnsw/index.py` | `HNSWIndex` / `BruteForceIndex` API: labels, filters, deletions, int8 storage + re-ranking, save/load, stats. |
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
index.add_items(X)  # parallel, lock-free batched insert
labels, dists = index.knn_query(X[:5], k=10, ef=64)
labels, dists = index.knn_query(X[:5], k=10, filter=np.arange(1000))  # only these labels
index.mark_deleted([3, 4])  # tombstones: kept in the graph, never returned
index.save("index.npz")
index = HNSWIndex.load("index.npz")
small = HNSWIndex(dim=64, quantize="int8")  # 4x less vector memory, see below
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

## Which parts matter? Ablations

Each variant changes one thing; cost is measured as **distance computations per
query** (hardware-independent: no timing noise). Exact search on 200k points costs
200,000.

![ablation](docs/ablation.png)

* **Clustered data (200 tight clusters in a 4-d latent space, embedded in 32-d).**
  Without the neighbour heuristic, recall plateaus at 0.95 however large `ef` gets:
  "take the M closest" spends every edge inside the node's own cluster, so some
  clusters end up unreachable. With the heuristic, layer-0 nodes even end up with
  fewer edges (10 vs 25 on average) and recall is 0.99 at `ef`=10. Removing the
  hierarchy keeps recall but doubles the cost at low `ef` (299 vs 149 distance
  computations): the upper layers are the shortcut to the right cluster.
* **SIFT 200k (128-d).** The heuristic still helps (at 1,100 computations: 0.981 vs
  0.958 recall). The hierarchy barely matters here: flat NSW is within ~5% of HNSW.
  This matches later research ("hubs" in high-dimensional data already act as
  highways), and it was the most surprising result of the project for me.
  I followed it up in a separate study, [When do HNSW's layers help?](docs/when_layers_help.md):
  they pay off when the data has few intrinsic dimensions; four of the five real datasets gained 1.3× or less.
* At 0.967 recall HNSW computes 899 distances per query instead of 200,000: **222×
  fewer**. M=32 buys recall at a fixed `ef` but costs more per query; efC=50 builds
  2.2× faster with a visibly worse graph.


## Memory: int8 quantisation and re-ranking

`HNSWIndex(..., quantize="int8")` stores each coordinate as an 8-bit code with one
float32 scale per vector (x ≈ scale × code), the graph search runs on the codes, and
`knn_query(..., rerank=X_float, rerank_k=40)` optionally re-sorts the best 40
candidates by exact distance using full-precision vectors that can stay on disk
(`np.memmap`). SIFT1M, M=16, efC=200:

| vectors in RAM | build | recall@10, ef=64 | best recall (ef=512) | QPS, ef=64 |
|---|---|---|---|---|
| float32, 512 MB | 107-130 s | 0.963 | 0.999 | 23,900-25,100 |
| int8, one global scale (old), 128 MB | 91-98 s | 0.943 | 0.973 | 25,400-30,300 |
| int8, one scale per vector (now), **132 MB** | 105 s | 0.952 | 0.984 | 19,500† |
| int8 (old scale) + re-rank 40 from float | 91 s | 0.962 | 0.999 | 17,100 |

† From a slower run of the VM. Side by side on 100k SIFT vectors the old and new versions have the
same speed (medians 44,200-45,600 and 45,400-45,700 QPS at ef=64).

GloVe-100, 1M, M=16, efC=200:

| vectors in RAM | recall@10, ef=64 | recall@10, ef=512 | loss against float at ef=512 |
|---|---|---|---|
| float32, 400 MB | 0.767 | 0.929 | - |
| int8, one global scale, no rotation | 0.750 | 0.899 | 0.030 |
| int8, one global scale + rotation (old) | 0.760 | 0.911 | 0.017 |
| int8, one scale per vector + rotation (now), **104 MB** | 0.764 | 0.922 | **0.007** |
| the same + re-rank 40 from float | 0.767 | 0.929 | 0.000 |

* Quantisation noise puts a ceiling on recall no matter how large `ef` gets:
  neighbours closer together than one quantisation step become indistinguishable.
  Re-ranking 40 candidates removes the ceiling.
* The int8 distance reads a quarter of the bytes. The re-rank step is a Python loop over
  queries and costs speed.
* **One scale per vector.** With a global scale, the single largest coordinate in the whole
  data set decides the step size for everybody, and most vectors use only part of the
  -127..127 range. Now every vector is stretched to fill the range and remembers its own
  scale: 4 extra bytes per vector and one extra multiplication per distance. The stored scale is
  \|x\| / \|code\|, so the decoded vector has exactly the original length and
  rounding only changes its direction.
* **Rotation.** Before quantising, vectors are multiplied by a random orthogonal
  matrix (`rotate=True`, default). It changes no distance, but spreads each vector's
  energy evenly over coordinates. It mattered a lot with the global scale; with
  per-vector scales it adds little (last table).

I had expected per-*dimension* scales to be the fix. Comparing the schemes without a graph (exact scan,
GloVe 1M, 1,000 queries, `bench/int8_schemes.py`) showed otherwise:

| int8 scheme, exact-scan recall@10 | no rotation | with rotation |
|---|---|---|
| one global scale | 0.956 | 0.972 (old default) |
| one global scale, clipped at 4 std | 0.974 | 0.981 |
| one scale per dimension | 0.975 | 0.975 |
| one scale per vector | 0.986 | 0.987 |
| one scale per vector, length kept | 0.988 | **0.989** (now) |
| the same, data mean removed first | - | 0.988 |

After rotation all dimensions already look alike, so a scale per dimension has little left to
correct. What still differs is how large each vector's own biggest coordinate is.

* Timing noise is real on a shared cloud VM: the same int8 build measured 145 s in
  one run and 95 s in another, and float builds ranged 107-130 s. Ranges above are
  from repeated runs (raw logs in `results/logs/`); recall numbers are deterministic.

## Does it help a real RAG system? Greenwashing Radar, 51 real reports

Greenwashing Radar extracts emissions, energy, water and waste KPIs from corporate
sustainability reports (Turkish and English PDFs, up to 340 pages). Before an LLM sees
anything, a retriever must pick the few passages that hold the numbers. Radar's
evaluation set has every KPI labelled with the PDF page it is printed on (transcribed by an
AI assistant and machine-checked against the page, not yet human-verified), so
retrieval can be scored exactly: for each (report, KPI type) pair, does a top-k
chunk come from a page where the gold value is printed?

* 51 reports with KPI labels (40 dev + 11 holdout), 18,316 chunks (Radar's own PDF
  parser and chunker), 277 (report, KPI type) queries. Query texts were written once,
  bilingually, before looking at results (`bench/radar_retrieval.py`).
* **lexical** = Radar's current retriever, unchanged (BM25 + char n-gram TF-IDF, RRF).
* **dense** = `intfloat/multilingual-e5-small` embeddings in **one corpus-wide
  minihnsw index**, searched with a per-report filter (graph search forced on, so the
  index is actually exercised).
* **hybrid** = RRF of the two rankings.

| retriever | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|
| lexical (Radar today) | 0.35 | 0.56 | 0.70 | 0.87 | 0.49 |
| dense (e5-small + minihnsw) | **0.42** | **0.65** | **0.81** | 0.89 | **0.57** |
| hybrid (RRF) | 0.38 | 0.61 | 0.79 | **0.91** | 0.54 |

Holdout only (11 reports from companies not in the dev set, 58 queries): hit@5
lexical 0.66, dense 0.69, hybrid **0.76**.

What this says, honestly:

* Dense retrieval finds the right page more often than Radar's lexical retriever,
  for every one of the 11 KPI types (hit@5 by type in `results/radar_retrieval.json`;
  the biggest gains are scope 3, renewable share and waste, where reports use many
  different phrasings).
* On the small holdout the margin shrinks and the hybrid is best, so the change I
  would ship to Radar is the hybrid, not dense alone.
* The filtered HNSW search returned 98.5% of the exact dense top-10, and every hit@k
  number above is identical to exact dense search: at this scale, the index costs
  nothing in quality.
* It also costs almost nothing in time: building the index over 18k chunks took
  1.8 s and all 277 filtered queries 5 s, while **embedding** the corpus with a small
  transformer on 4 CPU cores took 24 minutes. For a corpus this size the vector index
  is not the bottleneck; the embedding model is. HNSW starts to matter when the corpus
  grows to millions of chunks (the SIFT/GloVe results above).


## What failed, and what I learned from it

1. **Parallel writes that silently vanished.** The first parallel build put the
   per-node insert code directly inside a Numba `prange` loop. Tests passed on the
   serial path, but recall of the parallel build collapsed to 2-8%: every write into
   the adjacency arrays made inside the loop body was lost, so new nodes had no
   edges. Same code, moved into a separate (non-parallel) `@njit` function called
   from the `prange` body, works. I never pinned down which compiler pass causes it;
   the lesson was to test the parallel path against the serial one, which is now a
   test (`test_parallel_build_*`).
2. **The parallel build costs recall unless batch members can see each other.**
   Batched insertion means nodes in the same batch never find each other through
   the graph. With 2,000-node batches on SIFT1M, recall at ef=64 fell from 0.962
   (serial build) to 0.952, and throughput at equal ef dropped too. Adding each
   member's exact in-batch nearest neighbours to its candidate list (a small
   B × B brute force per batch) fixes most of it; numbers in the table above.
3. **95% recall is not a property of the algorithm, it is a property of the data.**
   With the same M=16 that gives 96% on SIFT at ef=64, GloVe-100 needs ef=512 to reach
   93% (hnswlib and faiss land at the same place, so this is the dataset, not a bug).
   Word vectors have high intrinsic dimension and hub points; it takes a denser graph
   (M=48) to get there. My first unit-test dataset (isotropic Gaussian blobs in 24-d)
   had the same problem: 93% recall for both minihnsw and hnswlib, until I switched to
   data with low intrinsic dimension, which is what real embeddings look like.
4. **Filtered search degrades exactly when you need it.** A filter that keeps 2% of
   the points makes the walk traverse most of the graph before it collects `ef`
   allowed results, and the stopping rule cannot kick in. The fix is the one vector
   databases use: below a selectivity threshold, scan the allowed subset exactly.
   For Radar (one report ≈ 2% of the corpus) the exact path is the right one, and the
   study below measures both.
5. **Maximum inner product is harder than cosine/L2.** Without normalisation, inner
   product is not a metric (a vector is not its own nearest neighbour; long vectors
   are everyone's neighbour). Same index, same data: 95% recall instead of 98%.
6. **Duplicates prune each other.** The heuristic drops a candidate that is as close to
   an already-kept neighbour as to the query; exact duplicates are at distance 0 from
   each other, so only one copy gets linked. Search still returns them (test
   `test_duplicate_vectors`), but heavy duplication thins the graph.
7. **"Brute force" is not one number.** My first NumPy baseline did 96 queries/s on
   SIFT1M because `argpartition` over 1M distances per query dominates, while faiss'
   flat index does 367/s. A speedup claim against the weak baseline is 250×;
   against the strong one it is 65×. The README leads with the honest one.
8. **Single-query latency pays Python overhead.** At small `ef` the Python wrapper
   (argument checks, dispatch into Numba) is a visible share of a 50-µs query. Batch
   queries amortise it; a C++ library does not have it.


## Reproduce

```bash
pip install -e ".[dev,bench]"
pytest -q                                            # 38 tests, ~1-2 min (most of it Numba compiling)
curl -O http://ann-benchmarks.com/sift-128-euclidean.hdf5
python bench/run_ann.py --data sift-128-euclidean.hdf5 --out results/sift1m.json
python bench/ablation.py --synthetic --out results/ablation_clustered.json
python bench/plots.py results/sift1m.json --outdir docs
python bench/int8_schemes.py --data glove-100-angular.hdf5 --out results/glove_int8_schemes.json
```

All numbers in this README come from `results/*.json`, produced by those scripts on a
4-vCPU / 16 GB cloud VM (Python 3.13, Numba 0.68, hnswlib 0.8.0, faiss-cpu 1.16.1).

## How this was built

I built this project with Claude (Claude Code) as a coding assistant. It wrote most of the
code, tests, benchmarks and documentation under my direction. The early commit messages do not mark
this individually, so I state it here.

## References

* Y. A. Malkov, D. A. Yashunin. *Efficient and robust approximate nearest neighbor
  search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 42(4), 2020
  (arXiv:1603.09320).
* M. Aumüller, E. Bernhardsson, A. Faithfull. *ANN-Benchmarks.* (datasets and protocol)
* hnswlib and faiss were used only as baselines in `bench/`; no code was taken from them.

## License

MIT
