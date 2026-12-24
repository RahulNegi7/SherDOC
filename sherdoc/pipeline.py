from dataclasses import dataclass, field

from .answer_checks import find_problems, is_refusal
from .chunking import Chunk, chunk_pages
from .embeddings import get_embedder
from .llm import get_llm
from .loaders import load_document
from .prompting import REFUSAL, SYSTEM_PROMPT, build_prompt, fit_passages
from .retrieval import HybridRetriever


@dataclass
class Answer:
    text: str
    sources: list[Chunk]  # the passages sent to the LLM; citation [1] is sources[0]
    refused: bool = False
    problems: list[str] = field(default_factory=list)  # warnings to show next to the answer


class RAGPipeline:
    def __init__(self, embedder: str = "sentence-transformers", llm: str = "gemini",
                 chunk_size: int = 800, overlap: int = 120,
                 llm_model: str | None = None, temperature: float = 0.1, max_output_tokens: int = 1024):
        self.embedder = get_embedder(embedder)
        self.llm_name = llm
        self.llm_opts = {"model": llm_model, "temperature": temperature, "max_output_tokens": max_output_tokens}
        self._llm = None
        self.chunk_size, self.overlap = chunk_size, overlap
        self.retriever: HybridRetriever | None = None
        self.chunks: list[Chunk] = []

    @property
    def llm(self):
        if self._llm is None:  # created lazily so retrieval-only runs need no API key
            self._llm = get_llm(self.llm_name, **self.llm_opts)
        return self._llm

    def ingest(self, *paths: str) -> int:
        pages = [pg for p in paths for pg in load_document(p)]
        self.chunks = chunk_pages(pages, self.chunk_size, self.overlap)
        self.retriever = HybridRetriever(self.chunks, self.embedder)
        return len(self.chunks)

    def ask(self, question: str, k: int = 4, mode: str = "hybrid",
            system_prompt: str = SYSTEM_PROMPT) -> Answer:
        if not self.retriever:
            raise RuntimeError("Call ingest() first")
        found = self.retriever.search(question, k=k, mode=mode)
        if not found:
            return Answer(REFUSAL, [], refused=True)  # nothing to read, so don't spend an LLM call
        sources = fit_passages(question, found, self.llm.context_window, self.llm.max_output_tokens,
                               system_prompt)
        reply = self.llm.generate(system_prompt, build_prompt(question, sources))
        problems = find_problems(reply.text, len(sources), reply.cut_off)
        if len(sources) < len(found):
            problems.append(f"Only {len(sources)} of {len(found)} passages fit in the model's context window.")
        return Answer(reply.text, sources, is_refusal(reply.text), problems)
