from typing import List, Optional
from pydantic import BaseModel, Field
from src.schemas.citation import Claim, Citation


class QueryRequest(BaseModel):
    """Payload for submitting a research question."""
    question: str = Field(..., description="Natural language research query")
    top_k: int = Field(default=5, description="Number of top retrieved passages to consider")


class UploadResponse(BaseModel):
    """Response payload after file ingestion."""
    file_name: str
    doc_id: str
    total_pages: int
    chunks_created: int
    message: str = "Document successfully ingested and indexed."


class QueryResponse(BaseModel):
    """API response for a research question query."""
    question: str
    summary_answer: str
    claims: List[Claim]
    has_sufficient_evidence: bool
    latency_ms: float
    sources: List[Citation]
