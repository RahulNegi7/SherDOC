"""Compare dense, BM25 and hybrid search at several values of k.

Run: python -m sherdoc.retrieval_experiment --doc file.pdf --eval questions.json
"""
import argparse
import json

from .chunk_experiment import answer_rank
from .chunking import chunk_pages
from .embeddings import get_embedder
from .filters import SearchFilter
from .loaders import load_document
from .retrieval import HybridRetriever

MODES = ["dense", "bm25", "hybrid"]
K_VALUES = [1, 2, 4, 8]
MAX_K = max(K_VALUES)


def answer_ranks(retriever: HybridRetriever, questions: list[dict], mode: str,
                 search_filter: SearchFilter | None = None) -> list[int | None]:
    """For each question, the position of the first chunk holding the answer.
    None means it was not in the top MAX_K."""
    ranks = []
    for item in questions:
        # Search once with the largest k. The top 4 is just the start of the top 8.
        ranked = retriever.search(item["question"], k=MAX_K, mode=mode, search_filter=search_filter)
        ranks.append(answer_rank(ranked, item["answer_snippet"]))
    return ranks


def hits_at(ranks: list[int | None], k: int) -> int:
    return sum(1 for rank in ranks if rank is not None and rank <= k)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """1 for a first place, 1/2 for a second, 0 for a miss, averaged over the questions."""
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


def print_summary(ranks_by_mode: dict[str, list[int | None]], n: int) -> None:
    print("| Search | " + " | ".join(f"hit@{k}" for k in K_VALUES) + f" | MRR@{MAX_K} |")
    print("|---" * (len(K_VALUES) + 2) + "|")
    for mode, ranks in ranks_by_mode.items():
        hits = " | ".join(f"{hits_at(ranks, k)}/{n}" for k in K_VALUES)
        print(f"| {mode} | {hits} | {mean_reciprocal_rank(ranks):.2f} |")


def print_disagreements(ranks_by_mode: dict[str, list[int | None]], questions: list[dict]) -> None:
    """Averages hide where the modes differ, so list every question they rank differently
    or that none of them finds."""
    print("| Question | " + " | ".join(ranks_by_mode) + " |")
    print("|---" * (len(ranks_by_mode) + 1) + "|")
    for i, item in enumerate(questions):
        ranks = [mode_ranks[i] for mode_ranks in ranks_by_mode.values()]
        if len(set(ranks)) > 1 or ranks[0] is None:
            shown = " | ".join(str(rank) if rank else f">{MAX_K}" for rank in ranks)
            print(f"| {item['question']} | {shown} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--embedder", default="sentence-transformers")
    args = ap.parse_args()

    chunks = chunk_pages(load_document(args.doc))  # default chunk size and overlap
    with open(args.eval, encoding="utf-8") as f:
        questions = json.load(f)
    retriever = HybridRetriever(chunks, get_embedder(args.embedder))
    ranks_by_mode = {mode: answer_ranks(retriever, questions, mode) for mode in MODES}

    print(f"{len(chunks)} chunks, {len(questions)} questions\n")
    print_summary(ranks_by_mode, len(questions))
    print("\nPosition of the answer, where the modes differ or all miss:\n")
    print_disagreements(ranks_by_mode, questions)


if __name__ == "__main__":
    main()
