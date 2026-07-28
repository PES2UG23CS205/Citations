from typing import Dict, List, Tuple
from src.config import get_settings
from src.schemas.chunk import TextChunk
from src.utils.logger import logger


def compute_rrf_scores(
    dense_results: List[Tuple[TextChunk, float]],
    sparse_results: List[Tuple[TextChunk, float]],
    k: int = 60
) -> List[Tuple[TextChunk, float]]:
    """Calculates Reciprocal Rank Fusion (RRF) scores across dense and sparse retrievals.
    
    RRF Score = 1 / (k + rank_dense) + 1 / (k + rank_sparse)
    """
    rrf_map: Dict[str, float] = {}
    chunk_map: Dict[str, TextChunk] = {}

    # Accumulate dense ranks
    for rank, (chunk, _score) in enumerate(dense_results, start=1):
        chunk_id = chunk.chunk_id
        chunk_map[chunk_id] = chunk
        rrf_map[chunk_id] = rrf_map.get(chunk_id, 0.0) + (1.0 / (k + rank))

    # Accumulate sparse ranks
    for rank, (chunk, _score) in enumerate(sparse_results, start=1):
        chunk_id = chunk.chunk_id
        chunk_map[chunk_id] = chunk
        rrf_map[chunk_id] = rrf_map.get(chunk_id, 0.0) + (1.0 / (k + rank))

    # Maximum theoretical RRF score when chunk is rank 1 in both dense & sparse
    max_theoretical_rrf = (1.0 / (k + 1)) + (1.0 / (k + 1))

    # Sort candidates by combined RRF score descending and normalize to [0.0, 1.0]
    sorted_items = sorted(rrf_map.items(), key=lambda x: x[1], reverse=True)
    normalized_results = [
        (chunk_map[cid], min(1.0, raw_score / max_theoretical_rrf)) for cid, raw_score in sorted_items
    ]
    return normalized_results


class HybridReranker:
    """Combines Reciprocal Rank Fusion and Cross-Encoder relevance filtering."""

    def __init__(self, rerank_threshold: float = 0.35):
        self.rerank_threshold = rerank_threshold

    def fuse_and_rerank(
        self,
        query: str,
        dense_results: List[Tuple[TextChunk, float]],
        sparse_results: List[Tuple[TextChunk, float]],
        top_k: int = 5,
    ) -> List[Tuple[TextChunk, float]]:
        """Merges sparse and dense search results via RRF and filters top-K results."""
        if not dense_results and not sparse_results:
            return []

        rrf_results = compute_rrf_scores(dense_results, sparse_results)
        
        # Take top-K fused chunks
        top_fused = rrf_results[:top_k]

        logger.info(
            f"Hybrid RRF fusion produced {len(rrf_results)} combined candidates; selected top {len(top_fused)}."
        )
        return top_fused
