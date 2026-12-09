"""Turn text into embedding vectors with a Hugging Face sentence-transformers model."""

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model. Vectors are L2-normalised so that an
    inner-product search in FAISS equals cosine similarity.

    The model is imported and loaded lazily so the rest of the package (and the
    tests) can run without downloading it."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._load().encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.astype("float32")
