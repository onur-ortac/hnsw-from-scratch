"""Does dense HNSW retrieval help Greenwashing Radar find the right page?

Ground truth: the Radar evaluation set (54 real sustainability reports, hand-labelled
KPIs with the 1-based PDF page each value is printed on). For every (report, KPI
metric) pair we ask each retriever for the top-k chunks of that report and score a hit
if any returned chunk lies on a page where the gold value is printed.

Retrievers
* lexical : Radar's own HybridRetriever (BM25 + char n-gram TF-IDF, RRF), unchanged
* dense   : multilingual-e5-small embeddings in ONE corpus-wide minihnsw index,
            searched with a per-report filter
* hybrid  : RRF of lexical and dense rankings

    python bench/radar_retrieval.py --radar /path/to/greenwashing-radar \
        --data /path/to/greenwashing-radar-data --out results/radar_retrieval.json

The Radar checkout is only read (it is copied to a temp dir before import so no
bytecode is written into it).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minihnsw import BruteForceIndex, recall_at_k
from minihnsw.rag import DenseStore, SentenceTransformerEmbedder, rrf

QUERIES = {
    "scope1": "Scope 1 direct GHG emissions tCO2e | Kapsam 1 doğrudan sera gazı emisyonları ton CO2e",
    "scope2": "Scope 2 indirect GHG emissions from purchased electricity tCO2e | Kapsam 2 dolaylı sera gazı emisyonları",
    "scope2_market": "Scope 2 market-based emissions tCO2e | Kapsam 2 pazar bazlı emisyonlar",
    "scope2_location": "Scope 2 location-based emissions tCO2e | Kapsam 2 konum bazlı emisyonlar",
    "scope3": "Scope 3 other indirect value chain emissions tCO2e | Kapsam 3 diğer dolaylı emisyonlar değer zinciri",
    "total_ghg": "total GHG emissions Scope 1 and 2 tCO2e | toplam sera gazı emisyonları Kapsam 1+2",
    "energy": "total energy consumption MWh GJ | toplam enerji tüketimi",
    "renewable_share": "share of renewable electricity percentage | yenilenebilir enerji payı yüzde",
    "water_withdrawal": "total water withdrawal m3 megalitres | toplam su çekimi m3",
    "water_consumption": "total water consumption m3 | toplam su tüketimi",
    "waste": "total waste generated tonnes hazardous non-hazardous | toplam atık miktarı ton tehlikeli tehlikesiz",
}
KS = (1, 3, 5, 10)


def load_radar(radar: Path):
    tmp = Path(tempfile.mkdtemp()) / "greenradar"
    shutil.copytree(radar / "src" / "greenradar", tmp, ignore=shutil.ignore_patterns("__pycache__"))
    sys.path.insert(0, str(tmp.parent))
    from greenradar.pdf import load_pdf
    from greenradar.rag import HybridRetriever, chunk_document

    return load_pdf, HybridRetriever, chunk_document


def gold_pairs(data: Path):
    pairs = []
    for split, folder in (("dev", "gold"), ("holdout", "gold_holdout")):
        for f in sorted((data / folder).glob("*.json")):
            g = json.loads(f.read_text())
            by_metric: dict[str, set[int]] = {}
            for k in g["kpis"]:
                by_metric.setdefault(k["metric"], set()).add(int(k["page"]))
            pdf = data / ("reports" if split == "dev" else "reports_holdout") / f"{g['id']}.pdf"
            for m, pages in by_metric.items():
                pairs.append(
                    {"doc": g["id"], "split": split, "metric": m, "pages": sorted(pages), "pdf": str(pdf)}
                )
    return pairs


def score(rankings, pairs, chunk_page):
    """rankings[i] = chunk ids (best first) for pair i."""
    out = {}
    for split in ("dev", "holdout", "all"):
        idx = [i for i, p in enumerate(pairs) if split in ("all", p["split"])]
        res = {}
        for k in KS:
            hits = [any(chunk_page[c] in pairs[i]["pages"] for c in rankings[i][:k]) for i in idx]
            res[f"hit@{k}"] = float(np.mean(hits))
        rr = []
        for i in idx:
            r = 0.0
            for rank, c in enumerate(rankings[i][:10]):
                if chunk_page[c] in pairs[i]["pages"]:
                    r = 1.0 / (rank + 1)
                    break
            rr.append(r)
        res["mrr@10"] = float(np.mean(rr))
        res["n"] = len(idx)
        out[split] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--cache", default="/tmp/radar_chunks.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    load_pdf, HybridRetriever, chunk_document = load_radar(a.radar)
    pairs = gold_pairs(a.data)
    docs = sorted({(p["doc"], p["pdf"]) for p in pairs})
    print(f"{len(docs)} reports, {len(pairs)} (report, metric) pairs", flush=True)

    # ---- parse + chunk with Radar's own code (cached: parsing ~5k pages takes minutes)
    cache = Path(a.cache)
    if cache.exists():
        parsed = json.loads(cache.read_text())
    else:
        parsed = {}
        for i, (doc_id, pdf) in enumerate(docs):
            t = time.perf_counter()
            d = load_pdf(pdf)
            parsed[doc_id] = [{"page": c.page, "text": c.text} for c in chunk_document(d)]
            print(
                f"  [{i + 1}/{len(docs)}] {doc_id}: {len(d.pages)} pages, {len(parsed[doc_id])} chunks, {time.perf_counter() - t:.1f}s",
                flush=True,
            )
        cache.write_text(json.dumps(parsed))

    from greenradar.rag import Chunk

    texts, meta, chunk_page = [], [], []
    doc_range = {}
    for doc_id, _ in docs:
        s = len(texts)
        for c in parsed[doc_id]:
            texts.append(c["text"])
            meta.append({"doc": doc_id, "page": c["page"]})
            chunk_page.append(c["page"])
        doc_range[doc_id] = (s, len(texts))
    print(f"corpus: {len(texts):,} chunks", flush=True)

    # ---- lexical: Radar's retriever, one per report (as Radar uses it)
    t = time.perf_counter()
    lex_rank = []
    retr_cache = {}
    for p in pairs:
        s, e = doc_range[p["doc"]]
        if p["doc"] not in retr_cache:
            retr_cache[p["doc"]] = HybridRetriever(
                [Chunk(i, c["page"], c["text"]) for i, c in enumerate(parsed[p["doc"]])]
            )
        hits = retr_cache[p["doc"]].search(QUERIES[p["metric"]], k=10)
        lex_rank.append([s + c.id for c, _ in hits])
    t_lex = time.perf_counter() - t

    # ---- dense: one HNSW index over the whole corpus, filtered per report
    emb = SentenceTransformerEmbedder(a.model)
    t = time.perf_counter()
    V = emb.with_prefix("passage: ")(texts)
    t_embed = time.perf_counter() - t
    print(f"embedded {len(texts):,} chunks in {t_embed:.0f}s", flush=True)
    store = DenseStore(
        emb.with_prefix("passage: "), emb.with_prefix("query: "), M=16, ef_construction=200, ef=64
    )
    t = time.perf_counter()
    store.add(texts, meta, vectors=V)
    t_build = time.perf_counter() - t

    qv = emb.with_prefix("query: ")([QUERIES[p["metric"]] for p in pairs])
    dense_rank, exact_rank = [], []
    t = time.perf_counter()
    doc_of = np.array([m["doc"] for m in meta])
    for i, p in enumerate(pairs):
        # brute_force_below=0 forces the filtered *graph* search even though each report
        # is only ~2% of the corpus, so this measures HNSW, not the exact fallback.
        ids, _ = store.index.knn_query(qv[i], 10, ef=64, filter=doc_of == p["doc"], brute_force_below=0.0)
        dense_rank.append([int(x) for x in ids[0] if x >= 0])
    t_dense = time.perf_counter() - t
    for i, p in enumerate(pairs):  # exact dense ranking, to separate model quality from index error
        s, e = doc_range[p["doc"]]
        bf = BruteForceIndex(V.shape[1], "cosine")
        bf.add_items(V[s:e], labels=np.arange(s, e))
        exact_rank.append([int(x) for x in bf.knn_query(qv[i], 10)[0][0] if x >= 0])
    index_recall = recall_at_k(
        np.array([r + [-1] * (10 - len(r)) for r in dense_rank]),
        np.array([r + [-2] * (10 - len(r)) for r in exact_rank]),
    )

    hyb_rank = [[d for d, _ in rrf([lx, dn])][:10] for lx, dn in zip(lex_rank, dense_rank, strict=True)]

    res = {
        "n_reports": len(docs), "n_pairs": len(pairs), "n_chunks": len(texts), "model": a.model,
        "hnsw_recall_vs_exact_dense": index_recall,
        "timing_s": {"lexical_all_queries": t_lex, "embed_corpus": t_embed, "hnsw_build": t_build, "dense_all_queries": t_dense},
        "lexical": score(lex_rank, pairs, chunk_page),
        "dense": score(dense_rank, pairs, chunk_page),
        "dense_exact": score(exact_rank, pairs, chunk_page),
        "hybrid": score(hyb_rank, pairs, chunk_page),
    }  # fmt: skip
    by_metric = {}
    for m in QUERIES:
        idx = [i for i, p in enumerate(pairs) if p["metric"] == m]
        if idx:
            sub = [pairs[i] for i in idx]
            by_metric[m] = {
                name: score([rk[i] for i in idx], sub, chunk_page)["all"]["hit@5"]
                for name, rk in (("lexical", lex_rank), ("dense", dense_rank), ("hybrid", hyb_rank))
            } | {"n": len(idx)}
    res["hit@5_by_metric"] = by_metric
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name in ("lexical", "dense", "hybrid"):
        print(name, json.dumps(res[name]["all"]))
    print("hnsw recall vs exact dense:", index_recall)


if __name__ == "__main__":
    main()
