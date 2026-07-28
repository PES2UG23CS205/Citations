import re
from typing import List
from src.config import get_settings
from src.schemas.chunk import TextChunk
from src.schemas.document import ParsedDocumentPage, DocumentParseResult
from src.utils.logger import logger


class TextChunker:
    """Sentence-aware recursive text chunker."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Estimates token count using whitespace and word splitting (~1.3 tokens per word)."""
        words = text.split()
        return max(1, int(len(words) * 1.3))

    def _split_sentences(self, text: str) -> List[str]:
        """Splits text into sentences using regular expressions."""
        sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])|(?<=\n\n)')
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk_page(self, page: ParsedDocumentPage) -> List[TextChunk]:
        """Chunks a single ParsedDocumentPage into TextChunk instances."""
        text = page.text_content.strip()
        if not text:
            return []

        sentences = self._split_sentences(text)
        chunks: List[TextChunk] = []

        current_sentences: List[str] = []
        current_tokens = 0
        chunk_idx = 1

        for sentence in sentences:
            sentence_tokens = self._estimate_tokens(sentence)

            if current_tokens + sentence_tokens > self.chunk_size and current_sentences:
                chunk_text = " ".join(current_sentences)
                chunk_id = f"{page.doc_id}_p{page.page_number}_c{chunk_idx}"

                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=page.doc_id,
                        doc_name=page.file_name,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        text=chunk_text,
                        token_count=self._estimate_tokens(chunk_text),
                        metadata=page.metadata,
                    )
                )

                chunk_idx += 1

                # Retain overlap sentences
                overlap_sentences: List[str] = []
                overlap_tokens = 0
                for prev_sent in reversed(current_sentences):
                    prev_tokens = self._estimate_tokens(prev_sent)
                    if overlap_tokens + prev_tokens <= self.chunk_overlap:
                        overlap_sentences.insert(0, prev_sent)
                        overlap_tokens += prev_tokens
                    else:
                        break

                current_sentences = overlap_sentences
                current_tokens = overlap_tokens

            current_sentences.append(sentence)
            current_tokens += sentence_tokens

        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunk_id = f"{page.doc_id}_p{page.page_number}_c{chunk_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=page.doc_id,
                    doc_name=page.file_name,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    token_count=self._estimate_tokens(chunk_text),
                    metadata=page.metadata,
                )
            )

        return chunks

    def chunk_document(self, parse_result: DocumentParseResult) -> List[TextChunk]:
        """Chunks all pages of a parsed document into a unified chunk list."""
        all_chunks: List[TextChunk] = []
        for page in parse_result.pages:
            page_chunks = self.chunk_page(page)
            all_chunks.extend(page_chunks)
        
        logger.info(f"Chunked document '{parse_result.file_name}' into {len(all_chunks)} chunks.")
        return all_chunks
