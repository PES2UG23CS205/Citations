from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ParsedDocumentPage(BaseModel):
    """Represents a single parsed page or structural section of a document."""
    doc_id: str = Field(..., description="Unique hash or string ID of the document")
    file_name: str = Field(..., description="Original filename")
    page_number: int = Field(..., description="1-indexed page number or section number")
    text_content: str = Field(..., description="Extracted raw text content")
    file_type: str = Field(..., description="Extension: pdf, docx, txt, md")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional document metadata")


class DocumentParseResult(BaseModel):
    """Container for all parsed pages of a document."""
    doc_id: str
    file_name: str
    file_type: str
    total_pages: int
    pages: List[ParsedDocumentPage]
