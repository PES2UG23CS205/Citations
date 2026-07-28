import pytest
from src.retrieval.bm25_search import BM25Retriever
from src.schemas.chunk import TextChunk


@pytest.fixture
def sample_bm25_chunks():
    return [
        TextChunk(
            chunk_id="c1",
            doc_id="d1",
            doc_name="report.txt",
            page_number=1,
            chunk_index=1,
            text="Invoice INV-99823 was paid on January 15th 2024.",
            token_count=10,
        ),
        TextChunk(
            chunk_id="c2",
            doc_id="d1",
            doc_name="report.txt",
            page_number=1,
            chunk_index=2,
            text="The project schedule was delayed by two weeks due to logistics.",
            token_count=10,
        ),
        TextChunk(
            chunk_id="c3",
            doc_id="d2",
            doc_name="policy.txt",
            page_number=1,
            chunk_index=1,
            text="All employees must complete compliance training annually.",
            token_count=8,
        ),
        TextChunk(
            chunk_id="c4",
            doc_id="d3",
            doc_name="handbook.txt",
            page_number=1,
            chunk_index=1,
            text="Travel expenses must be submitted within 30 business days.",
            token_count=9,
        ),
    ]


def test_bm25_exact_keyword_search(sample_bm25_chunks):
    retriever = BM25Retriever()
    retriever.build_index(sample_bm25_chunks)

    results = retriever.search("INV-99823", top_k=1)
    assert len(results) == 1
    top_chunk, score = results[0]
    assert top_chunk.chunk_id == "c1"
    assert score > 0.0


def test_bm25_empty_query(sample_bm25_chunks):
    retriever = BM25Retriever()
    retriever.build_index(sample_bm25_chunks)
    assert retriever.search("", top_k=5) == []
