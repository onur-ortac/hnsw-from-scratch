"""Drop-in retriever for Greenwashing Radar: Radar's lexical ranking fused with dense
minihnsw retrieval (the "hybrid" row of the README study).

Same interface as ``greenradar.rag.HybridRetriever``:

    retr = LexicalDenseRetriever.from_document(doc)
    for chunk, score in retr.search("Scope 1 emissions", k=5): ...

To use it inside Radar, replace ``HybridRetriever.from_document(doc)`` in
``greenradar/llm/extractor.py`` with ``LexicalDenseRetriever.from_document(doc)``.
For a corpus-wide index (many reports, one index, filtered by report id) use
``minihnsw.rag.DenseStore`` directly, as ``bench/radar_retrieval.py`` does.
"""

from __future__ import annotations

from functools import lru_cache

from greenradar.rag import HybridRetriever, chunk_document

from minihnsw.rag import DenseStore, SentenceTransformerEmbedder, rrf


@lru_cache(maxsize=1)
def _embedder(model: str = "intfloat/multilingual-e5-small"):
    return SentenceTransformerEmbedder(model)


class LexicalDenseRetriever:
    def __init__(self, chunks, model: str = "intfloat/multilingual-e5-small"):
        self.chunks = chunks
        self.lexical = HybridRetriever(chunks)
        emb = _embedder(model)
        self.dense = DenseStore(
            emb.with_prefix("passage: "), emb.with_prefix("query: "), M=16, ef_construction=200
        )
        self.dense.add([c.text for c in chunks], [{"i": i} for i in range(len(chunks))])

    @classmethod
    def from_document(cls, doc) -> LexicalDenseRetriever:
        return cls(chunk_document(doc))

    def search(self, query: str, k: int = 5, depth: int = 20):
        if not self.chunks:
            return []
        lex = [c.id for c, _ in self.lexical.search(query, k=depth)]
        den = [h.metadata["i"] for h in self.dense.search(query, k=depth)]
        fused = rrf([lex, den])[:k]
        return [(self.chunks[i], s) for i, s in fused]
