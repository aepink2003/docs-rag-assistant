"""Small fake components so tests run fast, offline, and without model downloads."""

import re
import zlib

import numpy as np


class HashingEmbedder:
    """Bag-of-words embedder: each word is hashed into one of `dim` buckets.
    Texts that share words end up with similar vectors, which is enough to test
    retrieval logic deterministically."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class EchoGenerator:
    """Returns the prompt it was given, so tests can inspect it."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "stub answer"
