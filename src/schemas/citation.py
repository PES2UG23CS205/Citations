from typing import List, Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Citation metadata connecting a claim to a source chunk and verbatim quote."""
    doc_name: str = Field(..., description="Source document filename")
    page_number: int = Field(..., description="1-indexed source page number")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    exact_verbatim_quote: str = Field(
        ..., description="Exact verbatim text quote from the source context passage backing the claim"
    )


class Claim(BaseModel):
    """Atomic factual statement with optional citation mapping."""
    claim_id: int = Field(..., description="Sequential claim number")
    statement: str = Field(..., description="Synthesized factual statement sentence")
    citation: Optional[Citation] = Field(
        default=None, description="Source citation backing this statement"
    )


class ResearchAnswer(BaseModel):
    """Structured research synthesis response payload."""
    summary_answer: str = Field(..., description="Full synthesized text answer formatted cleanly")
    claims: List[Claim] = Field(default_factory=list, description="List of atomic cited claims")
    has_sufficient_evidence: bool = Field(
        ..., description="True if provided context contains sufficient evidence to answer question"
    )
