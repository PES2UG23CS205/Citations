import hashlib
import os
from pathlib import Path
from typing import List, Union

import fitz  # PyMuPDF
import docx  # python-docx

from src.schemas.document import DocumentParseResult, ParsedDocumentPage
from src.utils.logger import logger


class UnsupportedFormatError(Exception):
    """Raised when an unsupported file extension is provided."""
    pass


class DocumentParser:
    """Parses PDF, DOCX, TXT, and Markdown documents into structured pages."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    @staticmethod
    def _generate_doc_id(file_name: str, content_bytes: bytes) -> str:
        """Generates a deterministic SHA256 document ID based on name and content."""
        hasher = hashlib.sha256()
        hasher.update(file_name.encode("utf-8"))
        hasher.update(content_bytes)
        return hasher.hexdigest()[:16]

    @classmethod
    def parse_file(cls, file_path: Union[str, Path]) -> DocumentParseResult:
        """Parses a local file from disk into structured document pages."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_ext = path.suffix.lower()
        if file_ext not in cls.SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(
                f"Unsupported file format '{file_ext}'. Supported formats: {cls.SUPPORTED_EXTENSIONS}"
            )

        with open(path, "rb") as f:
            content_bytes = f.read()

        if not content_bytes.strip():
            raise ValueError(f"File '{path.name}' is empty.")

        doc_id = cls._generate_doc_id(path.name, content_bytes)

        if file_ext == ".pdf":
            return cls._parse_pdf(path, doc_id, content_bytes)
        elif file_ext == ".docx":
            return cls._parse_docx(path, doc_id)
        elif file_ext in (".txt", ".md"):
            return cls._parse_text(path, doc_id, content_bytes, file_ext)
        else:
            raise UnsupportedFormatError(f"Format {file_ext} is not supported.")

    @classmethod
    def _parse_pdf(cls, path: Path, doc_id: str, content_bytes: bytes) -> DocumentParseResult:
        """Parses PDF document page-by-page using PyMuPDF."""
        pages: List[ParsedDocumentPage] = []
        
        doc = fitz.open(stream=content_bytes, filetype="pdf")
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(
                    ParsedDocumentPage(
                        doc_id=doc_id,
                        file_name=path.name,
                        page_number=page_idx,
                        text_content=text,
                        file_type="pdf",
                        metadata={"total_pages": len(doc)},
                    )
                )

        if not pages:
            logger.warning(f"PDF '{path.name}' contains no readable text pages.")

        return DocumentParseResult(
            doc_id=doc_id,
            file_name=path.name,
            file_type="pdf",
            total_pages=len(doc),
            pages=pages,
        )

    @classmethod
    def _parse_docx(cls, path: Path, doc_id: str) -> DocumentParseResult:
        """Parses DOCX document paragraph text."""
        doc = docx.Document(path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)

        pages = []
        if full_text:
            pages.append(
                ParsedDocumentPage(
                    doc_id=doc_id,
                    file_name=path.name,
                    page_number=1,
                    text_content=full_text,
                    file_type="docx",
                    metadata={"paragraph_count": len(paragraphs)},
                )
            )

        return DocumentParseResult(
            doc_id=doc_id,
            file_name=path.name,
            file_type="docx",
            total_pages=1,
            pages=pages,
        )

    @classmethod
    def _parse_text(cls, path: Path, doc_id: str, content_bytes: bytes, file_ext: str) -> DocumentParseResult:
        """Parses plain text or Markdown files."""
        text = content_bytes.decode("utf-8", errors="replace").strip()
        pages = []

        if text:
            pages.append(
                ParsedDocumentPage(
                    doc_id=doc_id,
                    file_name=path.name,
                    page_number=1,
                    text_content=text,
                    file_type=file_ext.lstrip("."),
                    metadata={},
                )
            )

        return DocumentParseResult(
            doc_id=doc_id,
            file_name=path.name,
            file_type=file_ext.lstrip("."),
            total_pages=1,
            pages=pages,
        )
