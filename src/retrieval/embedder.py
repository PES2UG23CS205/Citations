from functools import lru_cache
from typing import List
from sentence_transformers import SentenceTransformer
from src.config import get_settings
from src.utils.logger import logger


class BGEEmbedder:
    """Wrapper for BAAI/bge-small-en-v1.5 dense embedding model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        logger.info(f"Loading embedding model '{self.model_name}'...")
        self.model = SentenceTransformer(self.model_name)
        logger.info(f"Embedding model '{self.model_name}' loaded successfully.")

    def encode_text(self, text: str) -> List[float]:
        """Encodes a single text string into a 384-dim dense float vector."""
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Encodes a list of text strings into dense float vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()


@lru_cache()
def get_embedder() -> BGEEmbedder:
    """Cached singleton instance of BGEEmbedder."""
    settings = get_settings()
    return BGEEmbedder(model_name=settings.embedding_model_name)
