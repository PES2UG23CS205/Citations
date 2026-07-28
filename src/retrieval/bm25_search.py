import re
from typing import List, Optional, Tuple
from rank_bm25 import BM25Okapi
from src.schemas.chunk import TextChunk
from src.utils.logger import logger


class BM25Retriever:
    """In-memory BM25 sparse keyword search engine."""

    def __init__(self):
        self.chunks: List[TextChunk] = []
        self.bm25_index: Optional[BM25Okapi] = None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Alphanumeric tokenization preserving codes, numbers, and word terms."""
        cleaned = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = [t.strip() for t in cleaned.split() if t.strip()]
        return tokens

    def build_index(self, chunks: List[TextChunk]) -> None:
        """Constructs an in-memory BM25 index over provided text chunks."""
        self.chunks = chunks
        if not chunks:
            self.bm25_index = None
            return

        corpus_tokens = [self._tokenize(chunk.text) for chunk in chunks]
        self.bm25_index = BM25Okapi(corpus_tokens)
        logger.info(f"Built BM25 index over {len(chunks)} text chunks.")

    def search(self, query: str, top_k: int = 25) -> List[Tuple[TextChunk, float]]:
        """Queries BM25 index and returns top-K ranked text chunks with BM25 scores."""
        if not query.strip() or not self.bm25_index or not self.chunks:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25_index.get_scores(query_tokens)
        
        # Sort chunks by score in descending order
        scored_chunks = list(zip(self.chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        # Filter to chunks containing at least one query token
        valid_results: List[Tuple[TextChunk, float]] = []
        for chunk, score in scored_chunks:
            chunk_tokens_set = set(self._tokenize(chunk.text))
            if any(qt in chunk_tokens_set for qt in query_tokens):
                valid_results.append((chunk, float(score)))

        return valid_results[:top_k]
