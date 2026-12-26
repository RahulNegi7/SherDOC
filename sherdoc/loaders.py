"""Load PDF / Markdown / TXT files into page-level records."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Page:
    text: str
    source: str
    page: int  # 1-based; text/markdown files are a single page


def load_document(path: str) -> list[Page]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PyPdfError

        try:
            reader = PdfReader(str(p))
            pages = [Page((pg.extract_text() or "").strip(), p.name, i + 1) for i, pg in enumerate(reader.pages)]
        except (PyPdfError, DependencyError) as e:  # DependencyError: some encrypted files
            raise ValueError(f"Could not read {p.name}. It may be damaged or password-protected.") from e
        pages = [pg for pg in pages if pg.text]
        if not pages:
            raise ValueError(f"No extractable text in {p.name} (scanned PDF? OCR is not supported)")
        return pages
    if ext in {".md", ".txt", ".markdown"}:
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            raise ValueError(f"{p.name} is empty")
        return [Page(text, p.name, 1)]
    raise ValueError(f"Unsupported file type: {ext} (use .pdf, .md or .txt)")
