import argparse
from pathlib import Path

from .filters import SearchFilter, parse_pages
from .pipeline import RAGPipeline


def main():
    ap = argparse.ArgumentParser(description="Ask questions about a document")
    ap.add_argument("doc", nargs="*", help="PDF / .md / .txt file(s) to search; leave out to search every saved file")
    ap.add_argument("--llm", default="gemini", choices=["gemini", "ollama", "stub"])
    ap.add_argument("--model", help="LLM name, e.g. gemini-3.8-flash (default depends on --llm)")
    ap.add_argument("--embedder", default="sentence-transformers", choices=["sentence-transformers", "hashing"])
    ap.add_argument("-k", type=int, default=4, help="passages to retrieve (top-k)")
    ap.add_argument("--temperature", type=float, default=0.1, help="Ollama only; Gemini ignores it")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--pages", help="search only these pages, e.g. 13 or 10-20 (for a PDF)")
    ap.add_argument("--index-dir", default=".sherdoc_index", help="folder for the saved index")
    ap.add_argument("--no-save", action="store_true", help="keep the index in memory only")
    a = ap.parse_args()
    if a.no_save and not a.doc:
        ap.error("--no-save needs at least one document")
    try:
        first_page, last_page = parse_pages(a.pages) if a.pages else (None, None)
    except ValueError as e:
        ap.error(str(e))
    pipe = RAGPipeline(embedder=a.embedder, llm=a.llm, chunk_size=a.chunk_size,
                       overlap=min(120, a.chunk_size // 4), llm_model=a.model,
                       temperature=a.temperature, max_output_tokens=a.max_tokens,
                       index_dir=None if a.no_save else a.index_dir)
    try:
        pipe.ingest(*a.doc)
    except ValueError as e:
        ap.error(str(e))
    # The saved index may hold other files too, so search only the ones named on the command line.
    names = [Path(d).name for d in a.doc] or None
    search_filter = SearchFilter(names, first_page, last_page)
    count = sum(1 for c in pipe.chunks if search_filter.matches(c))
    files = sorted({c.source for c in pipe.chunks if search_filter.matches(c)})
    if a.doc and not a.no_save:
        print(f"Embedded now: {', '.join(pipe.new_files) or 'nothing, all files were already saved'}")
    print(f"Searching {count} chunks from: {', '.join(files) or 'no file'}. Ask a question (empty line to quit).")
    while (q := input("\n> ").strip()):
        ans = pipe.ask(q, k=a.k, search_filter=search_filter)
        print("\n" + ans.text)
        for problem in ans.problems:
            print(f"  WARNING: {problem}")
        if ans.sources:  # not "Sources": a refusal, or an answer citing only [1], did not use them all
            print("\nPassages the model read:")
        for i, c in enumerate(ans.sources, 1):
            print(f"  [{i}] {c.source} p.{c.page}: {c.text[:90]!r}...")


if __name__ == "__main__":
    main()
