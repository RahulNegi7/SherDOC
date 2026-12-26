"""Keep chunks, their embeddings and their metadata on disk with Chroma."""
import hashlib
from pathlib import Path

import chromadb
import numpy as np

from .chunking import Chunk
from .filters import SearchFilter


def hash_file(path: str) -> str:
    """Changes when the file's contents change, even if its name does not."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ChromaStore:
    def __init__(self, folder: str, collection_name: str):
        self.client = chromadb.PersistentClient(path=folder)
        self.collection = self.client.get_or_create_collection(
            collection_name,
            embedding_function=None,  # we always pass our own vectors
            configuration={"hnsw": {"space": "cosine"}},  # Chroma's default is squared L2 distance
        )
        self.positions: dict[str, int] = {}  # Chroma id -> place in the list from load_chunks()

    def has_file(self, source: str, file_hash: str) -> bool:
        """True if this exact version of the file is saved, with all of its chunks."""
        saved = self.collection.get(where={"source": source}, include=["metadatas"])["metadatas"]
        # A run stopped halfway through saving leaves too few chunks, so compare the count too.
        return bool(saved) and all(m["file_hash"] == file_hash and m["file_chunks"] == len(saved) for m in saved)

    def save_file(self, source: str, file_hash: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Save one file's chunks, replacing any older version of the file."""
        # Delete first: a shorter new version would otherwise leave old chunks behind.
        self.collection.delete(where={"source": source})
        ids = [f"{source}:{i}" for i in range(len(chunks))]
        metadatas = [{"source": source, "page": c.page, "number": i,
                      "file_hash": file_hash, "file_chunks": len(chunks)} for i, c in enumerate(chunks)]
        batch = self.client.get_max_batch_size()  # Chroma refuses more chunks than this in one call
        for start in range(0, len(chunks), batch):
            part = slice(start, start + batch)
            self.collection.add(ids=ids[part], embeddings=vectors[part], metadatas=metadatas[part],
                                documents=[c.text for c in chunks[part]])

    def load_chunks(self) -> list[Chunk]:
        """Every saved chunk, in document order. BM25 needs the text of all of them."""
        saved = self.collection.get(include=["documents", "metadatas"])
        rows = sorted(zip(saved["ids"], saved["documents"], saved["metadatas"]),
                      key=lambda row: (row[2]["source"], row[2]["number"]))
        self.positions = {chroma_id: i for i, (chroma_id, _, _) in enumerate(rows)}
        return [Chunk(i, text, meta["source"], meta["page"]) for i, (_, text, meta) in enumerate(rows)]

    def search(self, vector: np.ndarray, n: int, search_filter: SearchFilter | None = None) -> list[int]:
        """Positions of the n nearest chunks, best first. Call load_chunks() before this."""
        where = search_filter.to_chroma() if search_filter else None
        found = self.collection.query(query_embeddings=[vector], n_results=n, where=where, include=[])
        return [self.positions[chroma_id] for chroma_id in found["ids"][0]]
