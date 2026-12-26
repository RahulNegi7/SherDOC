"""Embedders. Default is a local sentence-transformers model (no API key)."""
import numpy as np


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model = SentenceTransformer(model_name)
        self.name = model_name.split("/")[-1]  # names the saved index

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class HashingEmbedder:
    """Dependency-light lexical embedder (word 1-2 grams, hashed). Used for tests/offline runs.
    It is NOT semantic: use SentenceTransformerEmbedder for real results."""

    def __init__(self, n_features: int = 2048):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.vec = HashingVectorizer(n_features=n_features, alternate_sign=False, ngram_range=(1, 2), norm="l2")
        self.name = f"hashing-{n_features}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray().astype(np.float32)


def get_embedder(name: str):
    if name == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder()
