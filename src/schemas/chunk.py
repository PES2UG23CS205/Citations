from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class TextChunk(BaseModel):
    """Represents a chunked segment of text with citation metadata."""
    chunk_id: str = Field(..., description="Unique ID for this chunk (e.g. docid_p1_c1)")
    doc_id: str = Field(..., description="Parent document ID")
    doc_name: str = Field(..., description="Parent document filename")
    page_number: int = Field(..., description="1-indexed source page number")
    chunk_index: int = Field(..., description="Sequential chunk index within document")
    text: str = Field(..., description="Cleaned chunk text content")
    token_count: int = Field(..., description="Estimated or calculated token count")
    start_char: Optional[int] = Field(default=0, description="Start character offset in page text")
    end_char: Optional[int] = Field(default=0, description="End character offset in page text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional context metadata")
