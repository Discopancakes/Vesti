"""Retrieval over your own files.

Point Vesti at a folder of notes, docs, or code and it can answer from them.
The embedding model and vector storage already exist for long-term memory, so
this is mostly chunking and an incremental index: only files whose mtime moved
are re-read, which keeps a re-index cheap enough to run on every startup.

Plain text formats are handled with no dependencies. PDFs work if `pypdf` is
installed, and are skipped with a note if not.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("vesti.rag")

# Extensions read directly as text.
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".org",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".rb", ".php",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".swift", ".kt", ".sh", ".bash",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".sql", ".html",
}
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".next",
    "target", ".idea", ".vscode",
}
MAX_FILE_BYTES = 5_000_000


@dataclass
class IndexReport:
    indexed: int = 0        # files re-read this run
    skipped: int = 0        # unchanged since last time
    removed: int = 0        # indexed previously, now gone
    chunks: int = 0
    errors: dict[str, str] = None

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = {}


def chunk_text(text: str, *, size: int = 1200, overlap: int = 150) -> list[str]:
    """Split into overlapping chunks, preferring paragraph boundaries.

    Overlap matters: a fact that straddles a boundary would otherwise be
    retrievable from neither chunk.
    """
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Back off to the last paragraph or sentence break in the tail.
            window = text[start:end]
            for pattern in ("\n\n", "\n", ". "):
                cut = window.rfind(pattern)
                if cut > size // 2:
                    end = start + cut + len(pattern)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def read_file(path: Path) -> str:
    """Extract text from one file, or return "" if it is not readable text."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("pypdf is not installed; run: pip install \"vesti[rag]\"")
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in TEXT_SUFFIXES or not suffix:
        return path.read_text("utf-8", errors="replace")
    return ""


def walk(roots: Iterable[str]) -> list[Path]:
    """Every indexable file under the configured roots."""
    found: list[Path] = []
    for root in roots:
        base = Path(root).expanduser()
        if base.is_file():
            found.append(base)
            continue
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS or part.startswith(".") for part in path.parts[len(base.parts):-1]):
                continue
            if path.name.startswith("."):
                continue
            suffix = path.suffix.lower()
            if suffix not in TEXT_SUFFIXES and suffix != ".pdf":
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            found.append(path)
    return sorted(set(found))


class DocumentIndex:
    def __init__(self, settings: Any, store: Any, backend: Any):
        self.settings = settings
        self.store = store
        self.backend = backend

    @property
    def roots(self) -> list[str]:
        return list(self.settings.rag.paths)

    @property
    def enabled(self) -> bool:
        return bool(self.settings.rag.enabled and self.roots)

    async def reindex(self, *, force: bool = False) -> IndexReport:
        """Bring the index up to date. Only changed files are re-read."""
        report = IndexReport()
        if not self.enabled:
            return report

        known = self.store.indexed_files()
        seen: set[str] = set()

        for path in walk(self.roots):
            key = str(path)
            seen.add(key)
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if not force and abs(known.get(key, -1) - mtime) < 1e-6:
                report.skipped += 1
                continue

            try:
                text = read_file(path)
            except Exception as exc:
                report.errors[key] = str(exc)
                continue
            chunks = chunk_text(
                text,
                size=self.settings.rag.chunk_size,
                overlap=self.settings.rag.chunk_overlap,
            )
            if not chunks:
                continue

            embeddings = await self._embed(chunks)
            stored = self.store.replace_document(
                key, list(zip(chunks, embeddings)), mtime
            )
            report.indexed += 1
            report.chunks += stored

        # Files that vanished should not linger in search results.
        for gone in set(known) - seen:
            self.store.forget_document(gone)
            report.removed += 1
        return report

    async def _embed(self, chunks: list[str]) -> list[list[float] | None]:
        try:
            vectors = await self.backend.embed(chunks)
        except Exception:
            # Without vectors the chunks are still keyword-searchable.
            log.warning("embedding unavailable; indexing %d chunks as text only", len(chunks))
            return [None] * len(chunks)
        if len(vectors) != len(chunks):
            return [None] * len(chunks)
        return vectors

    async def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        try:
            vectors = await self.backend.embed([query])
        except Exception:
            vectors = []
        if vectors:
            hits = self.store.search_documents_vector(
                vectors[0], limit=limit, min_similarity=self.settings.rag.min_similarity
            )
            if hits:
                return hits
        return self.store.search_documents_text(query, limit=limit)

    def stats(self) -> dict[str, Any]:
        return {**self.store.document_stats(), "paths": self.roots,
                "enabled": self.enabled}
