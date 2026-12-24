import argparse

from .pipeline import RAGPipeline


def main():
    ap = argparse.ArgumentParser(description="Ask questions about a document")
    ap.add_argument("doc", nargs="+", help="PDF / .md / .txt file(s)")
    ap.add_argument("--llm", default="gemini", choices=["gemini", "ollama", "stub"])
    ap.add_argument("--model", help="LLM name, e.g. gemini-3.8-flash (default depends on --llm)")
    ap.add_argument("--embedder", default="sentence-transformers", choices=["sentence-transformers", "hashing"])
    ap.add_argument("-k", type=int, default=4, help="passages to retrieve (top-k)")
    ap.add_argument("--temperature", type=float, default=0.1, help="Ollama only; Gemini ignores it")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=800)
    a = ap.parse_args()
    pipe = RAGPipeline(embedder=a.embedder, llm=a.llm, chunk_size=a.chunk_size,
                       overlap=min(120, a.chunk_size // 4), llm_model=a.model,
                       temperature=a.temperature, max_output_tokens=a.max_tokens)
    print(f"Indexed {pipe.ingest(*a.doc)} chunks. Ask a question (empty line to quit).")
    while (q := input("\n> ").strip()):
        ans = pipe.ask(q, k=a.k)
        print("\n" + ans.text)
        for problem in ans.problems:
            print(f"  WARNING: {problem}")
        if ans.sources:  # not "Sources": a refusal, or an answer citing only [1], did not use them all
            print("\nPassages the model read:")
        for i, c in enumerate(ans.sources, 1):
            print(f"  [{i}] {c.source} p.{c.page}: {c.text[:90]!r}...")


if __name__ == "__main__":
    main()
