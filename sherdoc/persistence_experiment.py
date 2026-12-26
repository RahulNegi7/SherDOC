"""Check that Chroma finds the same chunks as the in-memory index, how much time the saved
index saves, and what a second document and a file filter do to the results.

Run: python -m sherdoc.persistence_experiment --doc file.pdf --other other.pdf --eval questions.json
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

from .filters import SearchFilter
from .pipeline import RAGPipeline
from .retrieval_experiment import MAX_K, MODES, answer_ranks, print_summary


def timed_ingest(index_dir: str | None, embedder: str, *docs: str) -> tuple[RAGPipeline, float]:
    pipe = RAGPipeline(embedder=embedder, llm="stub", index_dir=index_dir)
    pipe.embedder.embed(["warm up"])  # the first call is slower and would distort the timing
    start = time.perf_counter()
    pipe.ingest(*docs)
    return pipe, time.perf_counter() - start


def count_same_results(a: RAGPipeline, b: RAGPipeline, questions: list[dict], mode: str) -> int:
    """Questions for which both indexes return the same chunks in the same order."""
    def texts(pipe, question):
        return [c.text for c in pipe.retriever.search(question, k=MAX_K, mode=mode)]
    return sum(1 for q in questions if texts(a, q["question"]) == texts(b, q["question"]))


def show(title: str, pipe: RAGPipeline, questions: list[dict], search_filter: SearchFilter | None = None) -> None:
    print(f"\n{title} ({len(pipe.chunks)} chunks in the index)\n")
    print_summary({mode: answer_ranks(pipe.retriever, questions, mode, search_filter) for mode in MODES},
                  len(questions))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True, help="the document the questions are about")
    ap.add_argument("--other", required=True, help="a second document, to get in the way")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--embedder", default="sentence-transformers")
    args = ap.parse_args()
    with open(args.eval, encoding="utf-8") as f:
        questions = json.load(f)

    # A new empty folder each time, so the first ingest really is a first ingest.
    # ignore_cleanup_errors: Windows cannot delete files that Chroma still has open.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        memory, memory_time = timed_ingest(None, args.embedder, args.doc)
        _, first_time = timed_ingest(folder, args.embedder, args.doc)
        saved, second_time = timed_ingest(folder, args.embedder, args.doc)
        print(f"Indexing time: memory {memory_time:.2f} s, Chroma first run {first_time:.2f} s, "
              f"Chroma second run {second_time:.2f} s")
        for mode in MODES:
            same = count_same_results(memory, saved, questions, mode)
            print(f"{mode}: same top {MAX_K} in the same order for {same}/{len(questions)} questions")
        show("In memory", memory, questions)
        show("Chroma, read back from disk", saved, questions)

        both, _ = timed_ingest(folder, args.embedder, args.doc, args.other)
        show("Both documents, no filter", both, questions)
        show("Both documents, filtered to the right file", both, questions,
             SearchFilter(sources=[Path(args.doc).name]))


if __name__ == "__main__":
    main()
