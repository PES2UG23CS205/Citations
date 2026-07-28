import pytest
from src.retrieval.vector_store import VectorStoreManager
from src.schemas.chunk import TextChunk


@pytest.fixture
def sample_chunks():
    return [
        TextChunk(
            chunk_id="doc1_p1_c1",
            doc_id="doc1",
            doc_name="physics.pdf",
            page_number=1,
            chunk_index=1,
            text="Quantum mechanics deals with atomic and subatomic particle behaviors.",
            token_count=10,
        ),
        TextChunk(
            chunk_id="doc1_p1_c2",
            doc_id="doc1",
            doc_name="physics.pdf",
            page_number=1,
            chunk_index=2,
            text="General relativity describes gravitation as a geometric property of spacetime.",
            token_count=10,
        ),
        TextChunk(
            chunk_id="doc2_p1_c1",
            doc_id="doc2",
            doc_name="finance.txt",
            page_number=1,
            chunk_index=1,
            text="Revenue increased by 15 percent quarter-over-quarter.",
            token_count=8,
        ),
    ]


def test_vector_store_indexing_and_search(sample_chunks):
    store = VectorStoreManager(collection_name="test_collection")
    store.clear()

    added = store.add_chunks(sample_chunks)
    assert added is True

    # Similarity search for Quantum
    results = store.similarity_search("quantum physics atomic particles", top_k=2)
    assert len(results) >= 1
    top_chunk, score = results[0]
    assert top_chunk.doc_name == "physics.pdf"
    assert "Quantum mechanics" in top_chunk.text
    assert score > 0.0
