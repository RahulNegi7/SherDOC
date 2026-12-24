import numpy as np
import pytest

from sherdoc.chunking import Chunk
from sherdoc.retrieval import HybridRetriever, rrf
from sherdoc.retrieval_experiment import answer_ranks, hits_at, mean_reciprocal_rank

TEXTS = [
    "The car needs regular maintenance.",
    "Error code E42 means the pump is blocked.",
    "Bananas are rich in potassium.",
    "Our office opens at nine.",
]


class FakeEmbedder:
    """Hand-made vectors, so the test knows what 'similar meaning' is without a real model.
    Text about vehicles points one way, everything else points the other way."""

    def embed(self, texts):
        about_vehicles = [any(w in t.lower() for w in ("car", "vehicle")) for t in texts]
        return np.array([[1.0, 0.0] if v else [0.0, 1.0] for v in about_vehicles], dtype=np.float32)


@pytest.fixture
def retriever():
    chunks = [Chunk(i, text, "a.txt", 1) for i, text in enumerate(TEXTS)]
    return HybridRetriever(chunks, FakeEmbedder())


def test_dense_finds_a_synonym_that_bm25_cannot(retriever):
    query = "vehicle upkeep"  # shares no word with the car chunk
    assert retriever.search(query, k=1, mode="dense")[0].id == 0
    assert retriever.search(query, k=1, mode="bm25") == []


def test_bm25_finds_an_exact_code(retriever):
    assert retriever.search("E42", k=1, mode="bm25")[0].id == 1


def test_hybrid_returns_results_from_both_searches(retriever):
    # Dense puts the car chunk first, BM25 puts the E42 chunk first.
    found = retriever.search("vehicle E42", k=2, mode="hybrid")
    assert {c.id for c in found} == {0, 1}


def test_top_k_limits_the_number_of_chunks(retriever):
    assert len(retriever.search("vehicle", k=3, mode="dense")) == 3


def test_rrf_scores_match_the_formula():
    scores = dict(rrf([[7, 8], [8]]))
    assert scores[7] == pytest.approx(1 / 61)
    assert scores[8] == pytest.approx(1 / 62 + 1 / 61)


def test_answer_ranks_reports_position_or_none(retriever):
    questions = [{"question": "E42 pump", "answer_snippet": "pump is blocked"},
                 {"question": "E42 pump", "answer_snippet": "not in any chunk"}]
    assert answer_ranks(retriever, questions, "bm25") == [1, None]


def test_metrics_by_hand():
    ranks = [1, 2, None, 4]
    assert [hits_at(ranks, k) for k in (1, 2, 4)] == [1, 2, 3]
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 2 + 0 + 1 / 4) / 4)
