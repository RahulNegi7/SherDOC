"""Limit a search to some files or pages, using the metadata kept with each chunk."""
from dataclasses import dataclass

from .chunking import Chunk


@dataclass
class SearchFilter:
    """Leave a field as None to not filter on it. A chunk must pass every field that is set."""
    sources: list[str] | None = None  # file names, e.g. ["report.pdf"]
    first_page: int | None = None
    last_page: int | None = None  # included

    def matches(self, chunk: Chunk) -> bool:
        """Used for BM25 and the in-memory index, which search in Python."""
        if self.sources is not None and chunk.source not in self.sources:
            return False
        if self.first_page is not None and chunk.page < self.first_page:
            return False
        if self.last_page is not None and chunk.page > self.last_page:
            return False
        return True

    def to_chroma(self) -> dict | None:
        """The same rules in Chroma's own filter language."""
        rules = []
        if self.sources is not None:
            rules.append({"source": {"$in": self.sources}})
        if self.first_page is not None:
            rules.append({"page": {"$gte": self.first_page}})
        if self.last_page is not None:
            rules.append({"page": {"$lte": self.last_page}})
        if not rules:
            return None
        # Chroma rejects an $and that holds only one rule.
        return rules[0] if len(rules) == 1 else {"$and": rules}


def parse_pages(text: str) -> tuple[int, int]:
    """'10-20' -> (10, 20) and '13' -> (13, 13)."""
    first, _, last = text.partition("-")
    try:
        pages = int(first), int(last or first)
    except ValueError:
        raise ValueError(f"Pages must look like 13 or 10-20, not {text!r}") from None
    if pages[0] > pages[1]:
        raise ValueError(f"First page is after last page: {text!r}")
    return pages
