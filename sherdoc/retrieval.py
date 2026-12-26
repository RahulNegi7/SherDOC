"""Dense + BM25 retrieval fused with Reciprocal Rank Fusion (RRF)."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .filters import SearchFilter

_tok = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _tok.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """rankings: lists of chunk ids, best first. Returns (id, score) best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """Keeps the vectors in memory and compares the question with every one of them."""

    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.embed([c.text for c in chunks])  # rows are L2-normalised
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def best_allowed(self, scores: np.ndarray, n: int, search_filter: SearchFilter | None) -> list[int]:
        """Filter before cutting to n. The other way round, the best n could all be
        from the wrong file and nothing would be left."""
        order = [int(i) for i in np.argsort(-scores)]
        if search_filter:
            order = [i for i in order if search_filter.matches(self.chunks[i])]
        return order[:n]

    def dense_ids(self, query: str, n: int, search_filter: SearchFilter | None = None) -> list[int]:
        q = self.embedder.embed([query])[0]
        return self.best_allowed(self.matrix @ q, n, search_filter)

    def bm25_ids(self, query: str, n: int, search_filter: SearchFilter | None = None) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [i for i in self.best_allowed(scores, n, search_filter) if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str = "hybrid", pool: int = 20,
               search_filter: SearchFilter | None = None) -> list[Chunk]:
        if mode == "dense":
            ids = self.dense_ids(query, k, search_filter)
        elif mode == "bm25":
            ids = self.bm25_ids(query, k, search_filter)
        else:
            fused = rrf([self.dense_ids(query, pool, search_filter), self.bm25_ids(query, pool, search_filter)])
            ids = [cid for cid, _ in fused[:k]]
        return [self.chunks[i] for i in ids]


class ChromaRetriever(HybridRetriever):
    """The same search, but the dense half is done by Chroma, on vectors saved to disk."""

    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder
        self.chunks = store.load_chunks()
        # Only the vectors are slow to make. BM25 is rebuilt from the saved text in milliseconds.
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def dense_ids(self, query: str, n: int, search_filter: SearchFilter | None = None) -> list[int]:
        return self.store.search(self.embedder.embed([query])[0], n, search_filter)
