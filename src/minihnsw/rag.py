"""Dense retrieval on top of ``HNSWIndex``: the piece a RAG pipeline actually calls.

    store = DenseStore(embedder)
    store.add(texts, metadata=[{"doc": "akcansa-2023-tr", "page": 169}, ...])
    store.search("Scope 1 emissions", k=5, where={"doc": "akcansa-2023-tr"})

One index can hold every document of a corpus; ``where`` turns into a filtered HNSW
search (or an exact scan of the subset when it is small, see ``HNSWIndex.knn_query``).
``rrf`` fuses rankings from different retrievers (e.g. BM25 + dense).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .index import HNSWIndex

Embedder = Callable[[Sequence[str]], np.ndarray]


@dataclass
class Hit:
    id: int
    score: float  # cosine similarity, higher is better
    text: str
    metadata: dict = field(default_factory=dict)


class DenseStore:
    def __init__(
        self,
        embed_passages: Embedder,
        embed_queries: Embedder | None = None,
        M: int = 16,
        ef_construction: int = 200,
        ef: int = 64,
    ):
        self.embed_passages = embed_passages
        self.embed_queries = embed_queries or embed_passages
        self.index: HNSWIndex | None = None
        self.params = {"M": M, "ef_construction": ef_construction, "ef": ef}
        self.texts: list[str] = []
        self.metadata: list[dict] = []

    def __len__(self) -> int:
        return len(self.texts)

    def add(self, texts: Sequence[str], metadata: Sequence[dict] | None = None, vectors=None) -> None:
        texts = list(texts)
        if not texts:
            return
        metadata = list(metadata) if metadata is not None else [{} for _ in texts]
        if len(metadata) != len(texts):
            raise ValueError("one metadata dict per text")
        V = np.asarray(self.embed_passages(texts) if vectors is None else vectors, np.float32)
        if self.index is None:
            self.index = HNSWIndex(V.shape[1], "cosine", **self.params)
        self.index.add_items(V, labels=np.arange(len(self.texts), len(self.texts) + len(texts)))
        self.texts += texts
        self.metadata += metadata

    def _mask(self, where) -> np.ndarray | None:
        if where is None:
            return None
        if callable(where):
            return np.fromiter((bool(where(m)) for m in self.metadata), bool, len(self.metadata))
        return np.fromiter(
            (all(m.get(k) == v for k, v in where.items()) for m in self.metadata), bool, len(self.metadata)
        )

    def delete(self, where) -> int:
        """Tombstone every chunk matching ``where`` (e.g. ``{"doc": "akcansa-2023-tr"}``
        before re-indexing a corrected report). Returns how many were deleted."""
        if self.index is None:
            return 0
        return self.index.mark_deleted(np.flatnonzero(self._mask(where)))

    def search(self, query: str, k: int = 5, where=None, ef: int | None = None) -> list[Hit]:
        return self.search_many([query], k, where, ef)[0]

    def search_many(
        self, queries: Sequence[str], k: int = 5, where=None, ef: int | None = None
    ) -> list[list[Hit]]:
        if self.index is None:
            return [[] for _ in queries]
        Q = np.asarray(self.embed_queries(list(queries)), np.float32)
        ids, d = self.index.knn_query(Q, k, ef=ef, filter=self._mask(where))
        out = []
        for row_i, row_d in zip(ids, d, strict=True):
            out.append(
                [
                    Hit(int(i), float(1.0 - dd), self.texts[i], self.metadata[i])
                    for i, dd in zip(row_i, row_d, strict=True)
                    if i >= 0
                ]
            )
        return out


def rrf(
    rankings: Iterable[Sequence[int]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_r w_r / (k + rank_r(d)). Rank-based, so it
    needs no score calibration between a BM25 and a cosine retriever."""
    scores: dict[int, float] = {}
    for r, ranking in enumerate(rankings):
        w = 1.0 if weights is None else weights[r]
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda t: -t[1])


# ----------------------------------------------------------------------- embedders
class HashingEmbedder:
    """Dependency-free text embedder: character n-grams hashed into ``dim`` buckets with
    a random sign (the "hashing trick"), sublinear term weights, L2-normalised.

    It is a dense sketch of a char n-gram TF vector, so it captures spelling overlap
    ("emisyonlarımız" ~ "emisyon"), not meaning. Useful for tests and offline demos;
    use a sentence-embedding model for real semantic retrieval.
    """

    def __init__(self, dim: int = 256, ngram: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.ngram = ngram

    def _h(self, g: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for r, t in enumerate(texts):
            t = f" {' '.join(t.lower().split())} "
            counts: dict[str, int] = {}
            for n in range(self.ngram[0], self.ngram[1] + 1):
                for i in range(len(t) - n + 1):
                    g = t[i : i + n]
                    counts[g] = counts.get(g, 0) + 1
            for g, c in counts.items():
                b, s = self._h(g)
                out[r, b] += s * (1.0 + np.log(c))
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model. For the E5 family pass the
    ``"query: "`` / ``"passage: "`` prefixes the model was trained with."""

    def __init__(
        self,
        model: str = "intfloat/multilingual-e5-small",
        prefix: str = "",
        batch_size: int = 64,
        device: str = "cpu",
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        self.prefix = prefix
        self.batch_size = batch_size

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            [self.prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def with_prefix(self, prefix: str) -> SentenceTransformerEmbedder:
        other = object.__new__(SentenceTransformerEmbedder)
        other.model, other.batch_size, other.prefix = self.model, self.batch_size, prefix
        return other
