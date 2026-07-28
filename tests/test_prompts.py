import pytest
from src.engine.prompts import SYSTEM_PROMPT, build_gemini_prompt
from src.schemas.chunk import TextChunk


def test_build_gemini_prompt():
    chunks = [
        TextChunk(
            chunk_id="doc1_p1_c1",
            doc_id="doc1",
            doc_name="report.pdf",
            page_number=1,
            chunk_index=1,
            text="The project budget was increased by $50,000.",
            token_count=8,
        )
    ]
    prompt = build_gemini_prompt("What was the budget change?", chunks)
    assert "What was the budget change?" in prompt
    assert "report.pdf" in prompt
    assert "doc1_p1_c1" in prompt
    assert "$50,000" in prompt


def test_system_prompt_rules():
    assert "EXCLUSIVELY" in SYSTEM_PROMPT
    assert "exact_verbatim_quote" in SYSTEM_PROMPT
    assert "has_sufficient_evidence" in SYSTEM_PROMPT
