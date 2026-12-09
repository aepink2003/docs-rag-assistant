"""Split documents into overlapping word-based chunks."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc: str  # source file name
    chunk_id: int  # position of the chunk inside its document
    text: str


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Split text into chunks of about `size` words, repeating `overlap` words
    between neighbouring chunks so a sentence cut at a boundary is still
    findable from either side."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def load_documents(folder: str | Path) -> dict[str, str]:
    """Read every .md and .txt file in a folder into {file name: text}."""
    folder = Path(folder)
    docs = {}
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs[path.name] = path.read_text(encoding="utf-8")
    if not docs:
        raise FileNotFoundError(f"No .md or .txt files found in {folder}")
    return docs


def build_chunks(docs: dict[str, str], size: int = 120, overlap: int = 30) -> list[Chunk]:
    chunks = []
    for name, text in docs.items():
        for i, piece in enumerate(chunk_text(text, size, overlap)):
            chunks.append(Chunk(doc=name, chunk_id=i, text=piece))
    return chunks
