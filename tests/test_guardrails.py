import pytest
from src.engine.guardrails import GuardrailEngine
from src.schemas.chunk import TextChunk
from src.schemas.citation import ResearchAnswer


@pytest.fixture
def chunk_pair():
    chunk = TextChunk(
        chunk_id="c1", doc_id="d1", doc_name="doc.txt", page_number=1, chunk_index=1,
        text="Sample text", token_count=2
    )
    return chunk, 0.20  # Low score below 0.35 threshold


def test_guardrail_refusal_low_score(chunk_pair):
    engine = GuardrailEngine(rerank_threshold=0.35)
    answer = ResearchAnswer(
        summary_answer="Guestimated answer",
        claims=[],
        has_sufficient_evidence=True
    )

    processed = engine.process_guardrails("Out of scope query", [chunk_pair], answer)
    assert processed.has_sufficient_evidence is False
    assert processed.summary_answer == engine.STANDARD_REFUSAL_MESSAGE


def test_guardrail_pass_high_score():
    engine = GuardrailEngine(rerank_threshold=0.35)
    chunk = TextChunk(
        chunk_id="c1", doc_id="d1", doc_name="doc.txt", page_number=1, chunk_index=1,
        text="Sample text", token_count=2
    )
    high_score_pair = (chunk, 0.85)

    answer = ResearchAnswer(
        summary_answer="Valid factual answer",
        claims=[],
        has_sufficient_evidence=True
    )

    processed = engine.process_guardrails("In scope query", [high_score_pair], answer)
    assert processed.has_sufficient_evidence is True
    assert processed.summary_answer == "Valid factual answer"
