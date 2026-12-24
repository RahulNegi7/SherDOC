"""Recursive, overlap-aware chunking that keeps source/page metadata."""
from dataclasses import dataclass

from .loaders import Page

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    page: int


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Split text into pieces <= size, preferring the coarsest separator."""
    if len(text) <= size:
        return [text]
    if not seps:  # hard cut as a last resort
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > size:
            out.extend(_split(piece, size, rest))
        else:
            out.append(piece)
    return out


def chunk_pages(pages: list[Page], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for pg in pages:
        pieces = _split(pg.text, chunk_size, SEPARATORS)
        cur = ""
        merged: list[str] = []
        for piece in pieces:  # greedily merge small pieces up to chunk_size
            if cur and len(cur) + len(piece) > chunk_size:
                merged.append(cur.strip())
                # overlap 0 needs its own case: cur[-0:] is cur[0:], the whole chunk
                tail = cur[-overlap:] if overlap > 0 else ""
                cur = tail + piece  # carry overlap into the next chunk
            else:
                cur += piece
        if cur.strip():
            merged.append(cur.strip())
        for text in merged:
            chunks.append(Chunk(len(chunks), text, pg.source, pg.page))
    return chunks
