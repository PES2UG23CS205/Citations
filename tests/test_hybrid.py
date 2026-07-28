import pytest
from src.retrieval.hybrid_reranker import compute_rrf_scores, HybridReranker
from src.schemas.chunk import TextChunk


@pytest.fixture
def chunk_a():
    return TextChunk(
        chunk_id="ca", doc_id="d1", doc_name="a.txt", page_number=1, chunk_index=1,
        text="Dense and sparse match text.", token_count=5
    )


@pytest.fixture
def chunk_b():
    return TextChunk(
        chunk_id="cb", doc_id="d2", doc_name="b.txt", page_number=1, chunk_index=1,
        text="Sparse only match text.", token_count=4
    )


def test_rrf_score_calculation(chunk_a, chunk_b):
    dense = [(chunk_a, 0.9)]
    sparse = [(chunk_b, 10.0), (chunk_a, 5.0)]

    results = compute_rrf_scores(dense, sparse, k=60)
    assert len(results) == 2
    # chunk_a is rank 1 in dense (1/61) and rank 2 in sparse (1/62) -> top score
    top_chunk, score = results[0]
    assert top_chunk.chunk_id == "ca"
    assert score > 0.03


def test_hybrid_reranker_fusion(chunk_a, chunk_b):
    reranker = HybridReranker(rerank_threshold=0.35)
    dense = [(chunk_a, 0.85)]
    sparse = [(chunk_b, 8.0)]

    fused = reranker.fuse_and_rerank("query text", dense, sparse, top_k=2)
    assert len(fused) == 2
