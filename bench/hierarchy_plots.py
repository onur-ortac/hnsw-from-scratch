"""Figures and summary tables for docs/when_layers_help.md, from results/hierarchy/*.json.

python bench/hierarchy_plots.py --indir results/hierarchy --outdir docs
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hierarchy_study import cost_at, saving
from plots import GRID, MUTED, TEXT, style

HNSW, FLAT, SEEDS = "#257de0", "#f47230", "#00b894"
BLUES = ["#9cc3f2", "#257de0", "#0f3f7a"]  # few -> many clusters
SHORT = {
    "geonames": "GeoNames towns",
    "fashion-mnist-784-euclidean": "Fashion-MNIST",
    "sift-128-euclidean": "SIFT",
    "nytimes-256-angular": "NYTimes",
    "glove-100-angular": "GloVe",
}
LABEL_AT = {"nytimes-256-angular": (2, -20, "center"), "sift-128-euclidean": (8, 8, "left")}
TARGET = 0.95


def group(cells, *keys):
    g = defaultdict(list)
    for c in cells:
        g[tuple(c.get(k) for k in keys)].append(c)
    return g


def mean(cells, f):
    v = [f(c) for c in cells]
    return None if any(x is None for x in v) else float(np.mean(v))


def cost(arm, minus=None, target=TARGET):
    def f(c):
        a = cost_at(c["arms"][arm], target)
        b = cost_at(c["arms"][minus], target) if minus else 0
        return None if a is None or b is None else a - b

    return f


def new(ncol, w=4.0, h=3.9, **kw):
    fig, axes = plt.subplots(1, ncol, figsize=(w * ncol, h), dpi=150, squeeze=False, **kw)
    for ax in axes[0]:
        style(ax)
    return fig, axes[0]


def finish(fig, out):
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def title(ax, s):
    ax.set_title(s, color=TEXT, fontsize=10.5, loc="left")


def log_ticks(ax, axis, ticks, labels=None):
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}ticks")(ticks, labels or [f"{t:g}" for t in ticks])
    getattr(ax, f"{axis}axis").minorticks_off()


def fig_dimension(cells, out):
    g = {k[0]: v for k, v in group([c for c in cells if c["ambient"] == c["d"]], "d").items()}
    ds = sorted(g)
    fig, (a, b) = new(2, 4.8)
    a.plot(
        ds,
        [mean(g[d], cost("oracle")) for d in ds],
        "-o",
        color=MUTED,
        lw=2,
        label="local search (start at the answer)",
    )
    a.plot(
        ds,
        [mean(g[d], cost("flat", "oracle")) for d in ds],
        "-o",
        color=FLAT,
        lw=2,
        label="getting there, flat graph",
    )
    a.plot(
        ds,
        [mean(g[d], cost("hnsw", "oracle")) for d in ds],
        "-o",
        color=HNSW,
        lw=2,
        label="getting there, HNSW layers",
    )
    log_ticks(
        a, "y", [10, 30, 100, 300, 1000, 3000, 10000], ["10", "30", "100", "300", "1,000", "3,000", "10,000"]
    )
    a.set_ylabel(f"distance computations at {TARGET:.0%} recall", color=TEXT)
    a.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    title(a, "Where the work goes")
    r = [mean(g[d], saving) for d in ds]
    b.axhline(1, color=MUTED, lw=1.2, ls="--")
    b.plot(ds, r, "-o", color=HNSW, lw=2)
    for d, y in zip(ds, r, strict=True):
        b.annotate(f"{y:.2f}×", (d, y), (4, 7), textcoords="offset points", fontsize=8.5, color=TEXT)
    b.set_ylim(0.8, max(r) * 1.12)
    b.set_ylabel("flat cost / HNSW cost", color=TEXT)
    title(b, "What the layers save (1 = nothing)")
    for ax in (a, b):
        log_ticks(ax, "x", ds)
        ax.set_xlabel("intrinsic dimension", color=TEXT)
    finish(fig, out)


def fig_clusters(cells, out):
    g = group(cells, "d", "n_clusters", "sep")
    ds, cs, seps = (sorted({k[i] for k in g}) for i in range(3))
    fig, axes = new(len(ds), 3.6, sharey=True)
    for ax, d in zip(axes, ds, strict=True):
        ax.axhline(1, color=MUTED, lw=1.2, ls="--")
        for c, col in zip(cs, BLUES, strict=True):
            r = [mean(g[d, c, s], saving) for s in seps]
            xy = [(s, y) for s, y in zip(seps, r, strict=True) if y is not None]
            if xy:
                ax.plot(*zip(*xy, strict=True), "-o", color=col, lw=2, label=f"{c:,} clusters")
        log_ticks(ax, "x", seps)
        ax.set_xlabel("cluster separation", color=TEXT)
        title(ax, f"{d} intrinsic dimensions")
    axes[0].set_ylabel("flat cost / HNSW cost", color=TEXT)
    axes[-1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    finish(fig, out)


def fig_size(cells, out):
    g = group(cells, "d", "n")
    ds = sorted({k[0] for k in g})
    fig, axes = new(len(ds), 3.2, sharey=True)
    for ax, d in zip(axes, ds, strict=True):
        ns = sorted(n for dd, n in g if dd == d)
        for arm, col, lab in (("flat", FLAT, "flat, random start"), ("seeds16", SEEDS, "flat, best of 16 starts"),
                              ("hnsw", HNSW, "HNSW layers")):  # fmt: skip
            ax.plot(ns, [mean(g[d, n], cost(arm, "oracle")) for n in ns], "-o", color=col, lw=2, label=lab)
        log_ticks(ax, "x", [1e4, 1e5, 1e6], ["10k", "100k", "1M"])
        log_ticks(ax, "y", [50, 100, 200, 400, 800])
        ax.set_xlabel("vectors", color=TEXT)
        title(ax, f"{d} dimensions")
    axes[0].set_ylabel("distance computations to get there", color=TEXT)
    axes[-1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    finish(fig, out)


REAL_TARGET = 0.90  # NYTimes never reaches 0.95 with M=16


def fig_real(real, dim, out):
    def gain(c):
        return saving(c, REAL_TARGET)

    fig, (ax,) = new(1, 6.8, 4.2)
    ax.axhline(1, color=MUTED, lw=1.2, ls="--")
    s = group([c for c in dim if c["ambient"] == c["d"]], "d")
    pts = sorted((mean(v, lambda c: c["lid"]), mean(v, gain)) for v in s.values())
    ax.plot(
        *zip(*pts, strict=True),
        "-o",
        color=GRID,
        mfc="white",
        mec=MUTED,
        lw=2,
        label="synthetic, one Gaussian blob",
    )
    xs, ys = [], []
    for (name,), v in group(real, "name").items():
        x, y = mean(v, lambda c: c["lid"]), mean(v, gain)
        if y is None:
            continue
        xs.append(x)
        ys.append(y)
        dx, dy, ha = LABEL_AT.get(name, (9, 5, "left"))
        ax.annotate(f"{SHORT[name]} ({v[0]['dim']}-d): {y:.2f}×", (x, y), (dx, dy), textcoords="offset points",
                    ha=ha, fontsize=8.5, color=TEXT)  # fmt: skip
    ax.plot(xs, ys, "o", color=HNSW, ms=9, mec="white", mew=1.5, label="real data")
    log_ticks(ax, "x", [2, 4, 8, 16, 32, 64])
    ax.set_xlabel("estimated intrinsic dimension", color=TEXT)
    ax.set_ylabel(f"flat cost / HNSW cost at {REAL_TARGET:.0%} recall", color=TEXT)
    ax.set_xlim(1.6, 90)
    ax.set_ylim(bottom=0.7)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    finish(fig, out)


ARMS = ["hnsw", "flat", "fixed", "layer0", "seeds16", "seeds64", "oracle"]


def table(cells, *keys, target=TARGET):
    print(f"cost at {target:.0%} recall")
    print(
        "| "
        + " | ".join(
            [*keys, "lid", "hubness", *ARMS, "flat/hnsw (min-max)", "reach hnsw/flat", "max recall hnsw/flat"]
        )
        + " |"
    )
    print("|" + "---|" * (len(keys) + len(ARMS) + 5))
    for k, v in group(cells, *keys).items():
        r = [saving(c, target) for c in v]
        rs = "-" if None in r else f"{np.mean(r):.2f} ({min(r):.2f}-{max(r):.2f})"
        costs = [mean(v, cost(a, target=target)) for a in ARMS]
        hub = f"{mean(v, lambda c: c['hubness']):.1f}" if "hubness" in v[0] else ""
        mr = [np.mean([max(p["recall"] for p in c["arms"][a]) for c in v]) for a in ("hnsw", "flat")]
        re = [np.mean([c[f"reach_{a}"] for c in v]) for a in ("hnsw", "flat")]
        row = [*map(str, k), f"{mean(v, lambda c: c['lid']):.1f}", hub,
               *("-" if c is None else f"{c:,.0f}" for c in costs), rs,
               f"{re[0]:.3f}/{re[1]:.3f}", f"{mr[0]:.3f}/{mr[1]:.3f}"]  # fmt: skip
        print("| " + " | ".join(row) + " |")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results/hierarchy")
    ap.add_argument("--outdir", default="docs")
    a = ap.parse_args()
    d = {p.stem: json.loads(p.read_text())["cells"] for p in Path(a.indir).glob("*.json")}
    o = Path(a.outdir)
    table(d["dimension"], "d", "ambient")
    table(d["clusters"], "d", "n_clusters", "sep")
    table(d["size"], "d", "n")
    table(d["real"], "name")
    table(d["real"], "name", target=REAL_TARGET)
    fig_dimension(d["dimension"], o / "layers_dimension.png")
    fig_clusters(d["clusters"], o / "layers_clusters.png")
    fig_size(d["size"], o / "layers_size.png")
    fig_real(d["real"], d["dimension"], o / "layers_real.png")


if __name__ == "__main__":
    main()
