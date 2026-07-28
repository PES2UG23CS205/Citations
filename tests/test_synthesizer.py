from unittest.mock import MagicMock
import pytest
from src.engine.synthesizer import GeminiSynthesizer
from src.schemas.chunk import TextChunk
from src.schemas.citation import ResearchAnswer


@pytest.fixture
def mock_gemini_response():
    json_data = """{
      "summary_answer": "The project budget was increased by $50,000.",
      "claims": [
        {
          "claim_id": 1,
          "statement": "The project budget was increased by $50,000.",
          "citation": {
            "doc_name": "report.pdf",
            "page_number": 1,
            "chunk_id": "doc1_p1_c1",
            "exact_verbatim_quote": "The project budget was increased by $50,000."
          }
        }
      ],
      "has_sufficient_evidence": true
    }"""
    mock_resp = MagicMock()
    mock_resp.text = json_data
    return mock_resp


def test_empty_contexts_refusal():
    synthesizer = GeminiSynthesizer(api_key="fake_key")
    answer = synthesizer.generate_answer("What is the budget?", [])
    assert answer.has_sufficient_evidence is False
    assert "do not contain sufficient evidence" in answer.summary_answer


def test_synthesizer_successful_parse(mock_gemini_response):
    synthesizer = GeminiSynthesizer(api_key="fake_key")
    synthesizer._client = MagicMock()
    synthesizer._client.models.generate_content.return_value = mock_gemini_response

    chunks = [
        TextChunk(
            chunk_id="doc1_p1_c1", doc_id="d1", doc_name="report.pdf",
            page_number=1, chunk_index=1,
            text="The project budget was increased by $50,000.", token_count=8
        )
    ]
    answer = synthesizer.generate_answer("What is the budget?", chunks)
    assert answer.has_sufficient_evidence is True
    assert len(answer.claims) == 1
    assert answer.claims[0].citation.doc_name == "report.pdf"
