from dataclasses import dataclass

from .chunking import Chunk, chunk_pages
from .embeddings import get_embedder
from .llm import get_llm
from .loaders import load_document
from .retrieval import HybridRetriever

PROMPT = """You answer questions using ONLY the numbered context passages below.
Rules:
- If the passages do not contain the answer, reply exactly: I don't know based on the provided document.
- Cite the passages you used like [1] or [2][3] after each claim.
- Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:"""


@dataclass
class Answer:
    text: str
    sources: list[Chunk]


class RAGPipeline:
    def __init__(self, embedder: str = "sentence-transformers", llm: str = "gemini",
                 chunk_size: int = 800, overlap: int = 120,
                 temperature: float = 0.1, max_output_tokens: int = 512):
        self.embedder = get_embedder(embedder)
        self.llm_name = llm
        self.llm_opts = {"temperature": temperature, "max_output_tokens": max_output_tokens}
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

    def ask(self, question: str, k: int = 4, mode: str = "hybrid") -> Answer:
        if not self.retriever:
            raise RuntimeError("Call ingest() first")
        sources = self.retriever.search(question, k=k, mode=mode)
        if not sources:
            return Answer("I don't know based on the provided document.", [])
        context = "\n\n".join(f"[{i+1}] (p.{c.page}) {c.text}" for i, c in enumerate(sources))
        return Answer(self.llm.generate(PROMPT.format(context=context, question=question)), sources)
