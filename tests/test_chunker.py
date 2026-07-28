import pytest
from src.ingestion.chunker import TextChunker
from src.schemas.document import DocumentParseResult, ParsedDocumentPage


@pytest.fixture
def sample_page():
    sentences = [
        f"This is sentence number {i} in the research test document." for i in range(1, 50)
    ]
    full_text = " ".join(sentences)
    return ParsedDocumentPage(
        doc_id="doc123",
        file_name="test.pdf",
        page_number=1,
        text_content=full_text,
        file_type="pdf",
        metadata={"total_pages": 1},
    )


def test_chunk_page(sample_page):
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_page(sample_page)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.doc_id == "doc123"
        assert chunk.doc_name == "test.pdf"
        assert chunk.page_number == 1
        assert chunk.chunk_id.startswith("doc123_p1_c")
        assert len(chunk.text) > 0


def test_chunk_document(sample_page):
    parse_result = DocumentParseResult(
        doc_id="doc123",
        file_name="test.pdf",
        file_type="pdf",
        total_pages=1,
        pages=[sample_page],
    )
    chunker = TextChunker(chunk_size=150, chunk_overlap=30)
    chunks = chunker.chunk_document(parse_result)
    assert len(chunks) >= 1
    assert chunks[0].doc_name == "test.pdf"
