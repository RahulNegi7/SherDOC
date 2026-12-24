"""Retrieval evaluation: does the top-k contain the passage that answers the question?
Eval file (JSON): [{"question": "...", "answer_snippet": "text that must appear in a retrieved chunk"}]
"""
import argparse
import json
import re

from .pipeline import RAGPipeline


def contains_snippet(text: str, snippet: str) -> bool:
    """Compare letters and digits only, because PDF text has line breaks and
    end-of-line hyphens ("Nonethe-\\nless") that a plain substring check trips on."""
    def simplify(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())
    return simplify(snippet) in simplify(text)


def evaluate(pipe: RAGPipeline, items: list[dict], k: int = 4) -> dict:
    result = {}
    for mode in ("dense", "bm25", "hybrid"):
        hits, rr = 0, 0.0
        for it in items:
            got = pipe.retriever.search(it["question"], k=k, mode=mode)
            pos = next((i for i, c in enumerate(got) if contains_snippet(c.text, it["answer_snippet"])), None)
            if pos is not None:
                hits += 1
                rr += 1.0 / (pos + 1)
        result[mode] = {f"hit@{k}": round(hits / len(items), 3), "mrr": round(rr / len(items), 3)}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", nargs="+", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--embedder", default="sentence-transformers")
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=800)
    a = ap.parse_args()
    pipe = RAGPipeline(embedder=a.embedder, llm="stub", chunk_size=a.chunk_size, overlap=min(120, a.chunk_size // 4))
    n = pipe.ingest(*a.doc)
    items = json.load(open(a.eval))
    print(f"{n} chunks, {len(items)} questions")
    for mode, m in evaluate(pipe, items, a.k).items():
        print(f"{mode:7s} {m}")


if __name__ == "__main__":
    main()
