from dataclasses import dataclass, field
from pathlib import Path

from .answer_checks import find_problems, is_refusal
from .chunking import Chunk, chunk_pages
from .embeddings import get_embedder
from .filters import SearchFilter
from .llm import get_llm
from .loaders import load_document
from .prompting import REFUSAL, SYSTEM_PROMPT, build_prompt, fit_passages
from .retrieval import ChromaRetriever, HybridRetriever


@dataclass
class Answer:
    text: str
    sources: list[Chunk]  # the passages sent to the LLM; citation [1] is sources[0]
    refused: bool = False
    problems: list[str] = field(default_factory=list)  # warnings to show next to the answer


class RAGPipeline:
    def __init__(self, embedder: str = "sentence-transformers", llm: str = "gemini",
                 chunk_size: int = 800, overlap: int = 120,
                 llm_model: str | None = None, temperature: float = 0.1, max_output_tokens: int = 1024,
                 index_dir: str | None = None):
        """index_dir: folder for the saved index. None keeps the index in memory only."""
        self.embedder = get_embedder(embedder)
        self.llm_name = llm
        self.llm_opts = {"model": llm_model, "temperature": temperature, "max_output_tokens": max_output_tokens}
        self._llm = None
        self.chunk_size, self.overlap = chunk_size, overlap
        self.retriever: HybridRetriever | None = None
        self.chunks: list[Chunk] = []
        self.new_files: list[str] = []  # files that the last ingest() had to embed
        self.store = None
        if index_dir:
            from .store import ChromaStore  # lazy: the in-memory index does not need Chroma

            # Vectors from different models, or chunks of different sizes, must not mix in one
            # search, so each combination of settings gets its own collection.
            self.store = ChromaStore(index_dir, f"{self.embedder.name}-{chunk_size}-{overlap}")

    @property
    def llm(self):
        if self._llm is None:  # created lazily so retrieval-only runs need no API key
            self._llm = get_llm(self.llm_name, **self.llm_opts)
        return self._llm

    def ingest(self, *paths: str) -> int:
        """Index the files and return the number of chunks that can be searched.
        With a saved index, that includes files saved earlier, and paths may be empty."""
        if self.store:
            self.retriever = self._ingest_to_disk(paths)
        else:
            pages = [pg for p in paths for pg in load_document(p)]
            self.retriever = HybridRetriever(chunk_pages(pages, self.chunk_size, self.overlap), self.embedder)
        self.chunks = self.retriever.chunks
        return len(self.chunks)

    def _ingest_to_disk(self, paths: tuple[str, ...]) -> ChromaRetriever:
        from .store import hash_file

        self.new_files = []
        for path in paths:
            source, file_hash = Path(path).name, hash_file(path)
            if self.store.has_file(source, file_hash):
                continue  # unchanged since last time, so skip the slow embedding step
            chunks = chunk_pages(load_document(path), self.chunk_size, self.overlap)
            vectors = self.embedder.embed([c.text for c in chunks])
            self.store.save_file(source, file_hash, chunks, vectors)
            self.new_files.append(source)
        if self.store.collection.count() == 0:
            raise ValueError("The saved index is empty. Give at least one document.")
        return ChromaRetriever(self.store, self.embedder)

    def ask(self, question: str, k: int = 4, mode: str = "hybrid",
            system_prompt: str = SYSTEM_PROMPT, search_filter: SearchFilter | None = None) -> Answer:
        if not self.retriever:
            raise RuntimeError("Call ingest() first")
        found = self.retriever.search(question, k=k, mode=mode, search_filter=search_filter)
        if search_filter and not any(search_filter.matches(c) for c in self.chunks):
            # Otherwise a wrong page number would look like "the document does not say".
            return Answer(REFUSAL, [], refused=True, problems=["No passage matches the file or page filter."])
        if not found:
            return Answer(REFUSAL, [], refused=True)  # nothing to read, so don't spend an LLM call
        sources = fit_passages(question, found, self.llm.context_window, self.llm.max_output_tokens,
                               system_prompt)
        reply = self.llm.generate(system_prompt, build_prompt(question, sources))
        problems = find_problems(reply.text, len(sources), reply.cut_off)
        if len(sources) < len(found):
            problems.append(f"Only {len(sources)} of {len(found)} passages fit in the model's context window.")
        return Answer(reply.text, sources, is_refusal(reply.text), problems)
