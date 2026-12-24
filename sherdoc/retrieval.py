"""Dense + BM25 retrieval fused with Reciprocal Rank Fusion (RRF)."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk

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
    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.embed([c.text for c in chunks])  # rows are L2-normalised
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def dense_ids(self, query: str, n: int) -> list[int]:
        q = self.embedder.embed([query])[0]
        sims = self.matrix @ q
        return list(np.argsort(-sims)[:n])

    def bm25_ids(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [int(i) for i in order if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str = "hybrid", pool: int = 20) -> list[Chunk]:
        if mode == "dense":
            ids = self.dense_ids(query, k)
        elif mode == "bm25":
            ids = self.bm25_ids(query, k)
        else:
            fused = rrf([self.dense_ids(query, pool), self.bm25_ids(query, pool)])
            ids = [cid for cid, _ in fused[:k]]
        return [self.chunks[int(i)] for i in ids]
