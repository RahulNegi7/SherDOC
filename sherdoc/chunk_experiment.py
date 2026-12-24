"""Compare chunk sizes and overlaps on one document and one question set.

Run: python -m sherdoc.chunk_experiment --doc file.pdf --eval questions.json
"""
import argparse
import json

from .chunking import Chunk, chunk_pages
from .embeddings import get_embedder
from .evaluate import contains_snippet
from .loaders import load_document
from .retrieval import HybridRetriever

CHUNK_SIZES = [200, 400, 800, 1600]
OVERLAP_RATIOS = [0.0, 0.15, 0.30]  # overlap as a share of the chunk size
TOP_K = 4
CHAR_BUDGET = 3200  # same amount of retrieved text for every setting


def answer_rank(ranked: list[Chunk], snippet: str) -> int | None:
    """Position (1 = best) of the first chunk holding the answer, or None."""
    for rank, chunk in enumerate(ranked, start=1):
        if contains_snippet(chunk.text, snippet):
            return rank
    return None


def take_within_budget(ranked: list[Chunk], budget: int) -> list[Chunk]:
    """Keep the best chunks until the next one would go over the budget."""
    kept, used = [], 0
    for chunk in ranked:
        if used + len(chunk.text) > budget:
            break
        kept.append(chunk)
        used += len(chunk.text)
    return kept


def run_setting(pages, questions, embedder, size: int, overlap: int, mode: str) -> dict:
    chunks = chunk_pages(pages, size, overlap)
    retriever = HybridRetriever(chunks, embedder)
    top_hits = budget_hits = cut = 0
    reciprocal_ranks = 0.0
    for item in questions:
        snippet = item["answer_snippet"]
        # Ask for plenty of chunks, because small chunks need many to fill the budget.
        ranked = retriever.search(item["question"], k=50, mode=mode, pool=50)
        rank = answer_rank(ranked[:TOP_K], snippet)
        if rank:
            top_hits += 1
            reciprocal_ranks += 1 / rank
        if answer_rank(take_within_budget(ranked, CHAR_BUDGET), snippet):
            budget_hits += 1
        # "Cut" means no chunk at all holds the full answer, so search cannot succeed.
        if not any(contains_snippet(c.text, snippet) for c in chunks):
            cut += 1
    return {"size": size, "overlap": overlap, "chunks": len(chunks), "top_hits": top_hits,
            "mrr": reciprocal_ranks / len(questions), "budget_hits": budget_hits, "cut": cut}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--embedder", default="sentence-transformers")
    ap.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    args = ap.parse_args()

    pages = load_document(args.doc)
    with open(args.eval, encoding="utf-8") as f:
        questions = json.load(f)
    embedder = get_embedder(args.embedder)  # loaded once, reused for every setting

    n = len(questions)
    print(f"{len(pages)} pages, {n} questions, {args.mode} search\n")
    print(f"| Chunk size | Overlap | Chunks | hit@{TOP_K} | MRR@{TOP_K} | Hit in {CHAR_BUDGET} chars | Answers cut |")
    print("|---|---|---|---|---|---|---|")
    for size in CHUNK_SIZES:
        for ratio in OVERLAP_RATIOS:
            r = run_setting(pages, questions, embedder, size, int(size * ratio), args.mode)
            print(f"| {r['size']} | {r['overlap']} | {r['chunks']} | {r['top_hits']}/{n} | {r['mrr']:.2f} "
                  f"| {r['budget_hits']}/{n} | {r['cut']} |")


if __name__ == "__main__":
    main()
