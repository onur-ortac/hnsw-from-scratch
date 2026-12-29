# When do HNSW's layers help?

HNSW stacks sparse "express" layers on top of a neighbour graph. My README ablation found that
removing them doubled the search cost on one clustered dataset and changed almost nothing on SIFT.
This study asks what decides that.

**Short answer.** A search has two costs: *getting to* the right region, and *searching* it. Layers
only reduce the first. They pay off when the data has few intrinsic dimensions (about 4 or fewer),
more so with many vectors and well-separated clusters. Beyond about 8 dimensions the local search
is so expensive that the saving disappears. On four of the five real datasets, simply
starting from the best of 16 random nodes was as good as having layers.

## Setup

For each dataset I built HNSW and a flat graph (`level_mult=0`), both with M=16 and
efConstruction=200, then measured **distance computations per query at 95% recall@10**
(1,000 queries, 2 seeds; 1 seed at 300k vectors and above). This count does not depend on the
machine. "Gain" is flat cost / HNSW cost, so 1.0 means the layers save nothing.

Searches on the flat graph began from three kinds of start:

- **random**: one random node per query. This is "flat" below.
- **best of 16**: the closest of 16 random nodes, with those 16 distances included in the cost.
- **the true nearest neighbour**: impossible in practice, but it shows the cost of local search
  alone. Anything above it is the cost of getting there.

"Intrinsic dimension" is the number of directions in which the data really varies, which can be
far below the number of stored coordinates.

## 1. Dimension: layers help only when it is low

![dimension](layers_dimension.png)

100k points in one Gaussian blob. From 2 to 64 dimensions, local search grows from 35 to about
9,300 distance computations. Getting there costs the flat graph roughly 90 to 340 throughout. The
gain falls from 3.4× in 2 dimensions to 1.5× in 4, 1.05× in 8, and nothing from 16 up.

Stored coordinates are irrelevant here: 4-dimensional data rotated into 128 coordinates gives the
same result as in 4 (1.49×). That has to be so, because the rotation changes no distance.

## 2. Size: with few dimensions, the gain grows with the data

![size](layers_size.png)

| vectors | 2 dimensions | 4 dimensions | 8 dimensions | 32 dimensions |
|---|---|---|---|---|
| 10k | 2.0× | 1.2× | 1.03× | 0.98× |
| 100k | 3.4× | 1.5× | 1.05× | 0.99× |
| 1M | 6.8× | 1.9× | 1.12× | not run (1.00× at 300k) |

With 100 times more points in 2 dimensions, getting there costs the flat graph 6.1 times more, but
HNSW only 1.8 times more. This is the scaling advantage the layers were designed for. It fades
as dimension rises.

## 3. Clusters: separation helps, but less than low dimension

![clusters](layers_clusters.png)

50k points. Separation is the distance between cluster centres relative to the distance between
points inside a cluster; at 1 the clusters overlap.

- In 4 dimensions, separating 10 clusters raises the gain from 1.4× to 1.9×.
- In 16 and 64 dimensions, where a single blob gains nothing, well-separated clusters bring back
  1.1× to 1.3×. Clustering therefore matters on its own, but the effect is modest.
- With 1,000 clusters (about 50 points each) the gain is smaller than with 100.
- In both graphs at least 99.9% of the nodes could be reached from the first node. The layers saved work here; they did
  not rescue unreachable clusters.

## 4. Real data

![real data](layers_real.png)

Up to 200k vectors each, at 90% recall because NYTimes never reaches 95% with M=16.

| dataset | stored / estimated intrinsic dim. | flat | HNSW | best of 16 | gain from layers |
|---|---|---|---|---|---|
| GeoNames towns (points on the globe) | 3 / 1.8 | 400 | 106 | 200 | **3.76×** |
| Fashion-MNIST (60k) | 784 / 13.1 | 289 | 224 | 224 | 1.29× |
| SIFT | 128 / 18.2 | 611 | 556 | 543 | 1.10× |
| NYTimes | 256 / 15.8 | 5,320 | 5,177 | 5,324 | 1.03× |
| GloVe | 100 / 29.9 | 3,304 | 3,276 | 3,276 | 1.01× |

Real data follows the synthetic trend with one useful exception: Fashion-MNIST gains more than a
Gaussian blob of similar intrinsic dimension. Its local search is cheap (141 computations, against
4,354 for NYTimes), so the saving is still visible. **Intrinsic dimension alone does not predict the
gain; the balance between the two costs does.**

## 5. Do you need layers, or just a better start?

Starting from the best of 16 random nodes matched HNSW within 4%, or beat it, on every real dataset
except GeoNames. It fell behind where layers help most: on 1M points in 2 dimensions it needed 304
computations against HNSW's 117. On clustered data it was at most 13% behind, except at 4
dimensions, where the gap reached 24%.

The layers also have no visible effect on the graph underneath. Searching HNSW's own bottom layer
from a random start costs the same as searching the flat graph. Their benefit comes from where the
search starts.

## How this fits earlier work

- [Lin & Zhao (2019)](https://arxiv.org/abs/1904.02077) reported that the hierarchy stops helping at
  around 32 dimensions, on uniform random data with 10M points. Sections 1 and 2 agree in direction.
  My cut-off is lower, but I used smaller and differently distributed data.
- [Munyampirwa et al., "Down with the Hierarchy"](https://arxiv.org/abs/2412.01940) found no benefit
  on high-dimensional benchmarks and credit "hub" nodes that act as highways. I did not test that
  explanation. The cost split here is a simpler, compatible reason for the small gain: there is
  little left to save.
- [Adaptive entry points](https://arxiv.org/abs/2402.04713) studies better starting nodes for other
  graph indexes, close in spirit to section 5.

What I add is separating intrinsic dimension, cluster separation and size in one controlled setup,
and splitting the cost in two. I made only a short literature search, so I do not claim this is new.

## Limits

- Synthetic clusters are equal-sized Gaussian blobs, and queries come from the same distribution as
  the data. Queries unlike the data, such as text searching images, may need more navigation.
- One setting of M and efConstruction, and at most 1M vectors. The trend in section 2 suggests the
  gain could be larger at bigger sizes.
- Costs count distances, not time or memory.
- At low dimension even the smallest search (`ef=10`) exceeds 95% recall, so those rows compare
  costs at `ef=10`.
- The intrinsic dimension estimate uses 100 neighbours and is unreliable when clusters hold fewer
  points than that (the 1,000-cluster runs).
- I tried only 16 and 64 random starts, so 16 is not a tuned value.

## An open question

**Can an index tell from a small sample whether it needs layers?** The two costs can be measured on a
sample: search from a random start, then from the true neighbour, and compare. The hard part is
extrapolating from the sample to the full size, since section 2 shows that the gain depends on size.
A first test would be to predict the 1M gains above from the 10k and 30k runs.

## Reproduce

```bash
pip install -e ".[dev,bench]"
python bench/hierarchy_study.py dimension --seeds 2 --out results/hierarchy/dimension.json
python bench/hierarchy_study.py size --seeds 2 --out results/hierarchy/size.json
python bench/hierarchy_study.py clusters --n 50000 --seeds 2 --out results/hierarchy/clusters.json
python bench/hierarchy_study.py real --n 200000 --seeds 2 --datadir data --out results/hierarchy/real.json
python bench/hierarchy_plots.py   # figures and full tables
```

`data/` needs the SIFT, GloVe, NYTimes and Fashion-MNIST files from
[ann-benchmarks](https://github.com/erikbern/ann-benchmarks) and `cities500.zip` from
[GeoNames](https://download.geonames.org/export/dump/) (CC BY 4.0). The experiments and this report
were made with Claude (Claude Code).
