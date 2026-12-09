"""A FAISS vector index over document chunks."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from .chunking import Chunk


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class VectorIndex:
    """Stores chunk embeddings in a FAISS inner-product index.

    With normalised vectors, inner product equals cosine similarity, so scores
    are in [-1, 1] and higher means more similar."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        vectors = np.ascontiguousarray(self.embedder.embed([c.text for c in chunks]), dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = list(chunks)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        """Return the top-k (chunk, score) pairs, best first."""
        if self.index is None:
            raise RuntimeError("Index is empty. Call build() or load() first.")
        k = min(k, len(self.chunks))
        q = np.ascontiguousarray(self.embedder.embed([query]), dtype="float32")
        scores, ids = self.index.search(q, k)
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "vectors.faiss"))
        (folder / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2), encoding="utf-8"
        )

    def load(self, folder: str | Path) -> None:
        folder = Path(folder)
        self.index = faiss.read_index(str(folder / "vectors.faiss"))
        raw = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        self.chunks = [Chunk(**c) for c in raw]
