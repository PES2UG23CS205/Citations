import pytest
from src.engine.verifier import CitationVerifier
from src.schemas.chunk import TextChunk
from src.schemas.citation import ResearchAnswer, Claim, Citation


@pytest.fixture
def sample_context():
    return [
        TextChunk(
            chunk_id="c1", doc_id="d1", doc_name="financials.pdf", page_number=2, chunk_index=1,
            text="Net income for the fiscal year reached $14.2 million dollars.", token_count=10
        )
    ]


def test_valid_quote_verification(sample_context):
    answer = ResearchAnswer(
        summary_answer="Income reached $14.2 million.",
        claims=[
            Claim(
                claim_id=1,
                statement="Income reached $14.2 million.",
                citation=Citation(
                    doc_name="financials.pdf",
                    page_number=2,
                    chunk_id="c1",
                    exact_verbatim_quote="Net income for the fiscal year reached $14.2 million dollars."
                )
            )
        ],
        has_sufficient_evidence=True
    )

    verified = CitationVerifier.verify_answer(answer, sample_context)
    assert verified.claims[0].citation is not None
    assert verified.claims[0].citation.chunk_id == "c1"


def test_invalid_quote_purging(sample_context):
    answer = ResearchAnswer(
        summary_answer="Fake claim here.",
        claims=[
            Claim(
                claim_id=1,
                statement="Fake claim.",
                citation=Citation(
                    doc_name="financials.pdf",
                    page_number=2,
                    chunk_id="c1",
                    exact_verbatim_quote="This quote does not exist anywhere in source text."
                )
            )
        ],
        has_sufficient_evidence=True
    )

    verified = CitationVerifier.verify_answer(answer, sample_context)
    # The fake citation should be purged to None
    assert verified.claims[0].citation is None
