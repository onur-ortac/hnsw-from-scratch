"""Make the README figures from results/*.json.

python bench/plots.py results/sift1m.json results/glove1m.json --outdir docs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed categorical order: the same library always gets the same colour
COLORS = {"minihnsw": "#257de0", "hnswlib": "#f47230", "faiss_hnsw": "#00b894", "brute": "#6b6b6b"}
NAMES = {"minihnsw": "minihnsw (this repo)", "hnswlib": "hnswlib (C++)", "faiss_hnsw": "faiss HNSW (C++)"}
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def recall_qps(res, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    style(ax)
    for lib in ("minihnsw", "hnswlib", "faiss_hnsw"):
        run = res["runs"].get(lib)
        if not run:
            continue
        pts = run["points"]
        ax.plot([p["recall"] for p in pts], [p["qps"] for p in pts], "-o", color=COLORS[lib], lw=2, ms=4.5,
                mec="white", mew=1, label=NAMES[lib])  # fmt: skip
    brute = [r for k, r in res["runs"].items() if k.startswith("brute")]
    best = max(brute, key=lambda r: r["points"][0]["qps"]) if brute else None
    if best:
        q = best["points"][0]["qps"]
        ax.axhline(q, color=COLORS["brute"], lw=1.2, ls="--")
        ax.text(0.5, q * 1.15, f"exact brute force (best of numpy / faiss flat): {q:,.0f} QPS", color=MUTED, fontsize=8.5,
                transform=ax.get_yaxis_transform())  # fmt: skip
    ax.set_yscale("log")
    ax.set_xlabel("10-recall@10", color=TEXT)
    ax.set_ylabel(f"queries per second ({res['threads']} threads, log)", color=TEXT)
    ax.set_title(f"{res['dataset']}: {res['n']:,} vectors, dim {res['dim']}, M={res['M']}, efC={res['ef_construction']}",
                 color=TEXT, fontsize=10.5, loc="left")  # fmt: skip
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 0.12), labelcolor=TEXT)
    ax.set_xlim(
        left=max(0.6, min(p["recall"] for r in res["runs"].values() for p in r["points"] if p["ef"]) - 0.02)
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


ABL_COLORS = {
    "HNSW (heuristic, hierarchy)": "#257de0",
    "no hierarchy (flat NSW)": "#f47230",
    "no heuristic (M closest)": "#00b894",
    "neither": "#6b6b6b",
}


def ablation(paths, out):
    """recall vs distance evaluations per query, one panel per dataset."""
    res = [json.loads(Path(p).read_text()) for p in paths]
    fig, axes = plt.subplots(1, len(res), figsize=(5.2 * len(res), 4.2), dpi=150, squeeze=False)
    for ax, r in zip(axes[0], res, strict=True):
        style(ax)
        for name, col in ABL_COLORS.items():
            v = r["variants"].get(name)
            if not v:
                continue
            pts = v["points"]
            ax.plot([p["dist_evals"] for p in pts], [p["recall"] for p in pts], "-o", color=col, lw=2, ms=4.5,
                    mec="white", mew=1, label=name)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlabel("distance computations per query (log)", color=TEXT)
        ax.set_ylabel("10-recall@10", color=TEXT)
        ax.set_title(f"{r['dataset']} ({r['n']:,} vectors)", color=TEXT, fontsize=10.5, loc="left")
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="*")
    ap.add_argument("--outdir", default="docs")
    ap.add_argument("--ablation", nargs="*", default=[])
    a = ap.parse_args()
    if a.ablation:
        ablation(a.ablation, Path(a.outdir) / "ablation.png")
    for r in a.results:
        res = json.loads(Path(r).read_text())
        recall_qps(res, Path(a.outdir) / f"recall_qps_{Path(r).stem}.png")


if __name__ == "__main__":
    main()
