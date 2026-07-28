import re
from typing import Dict, List
from src.schemas.chunk import TextChunk
from src.schemas.citation import ResearchAnswer, Claim, Citation
from src.utils.logger import logger


class CitationVerifier:
    """Verifies that generated claim citations match source context passages."""

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalizes whitespace and lowercases text for matching."""
        return re.sub(r"\s+", " ", text.strip().lower())

    @classmethod
    def verify_quote_in_text(cls, quote: str, chunk_text: str) -> bool:
        """Verifies whether quote exists in chunk text via exact substring or fuzzy match."""
        if not quote.strip() or not chunk_text.strip():
            return False

        norm_quote = cls._normalize_text(quote)
        norm_chunk = cls._normalize_text(chunk_text)

        # 1. Exact substring check (case & whitespace insensitive)
        if norm_quote in norm_chunk:
            return True

        # 2. Token overlap fuzzy check (>85% matching tokens)
        quote_words = set(norm_quote.split())
        chunk_words = set(norm_chunk.split())

        if not quote_words:
            return False

        matching_words = quote_words.intersection(chunk_words)
        match_ratio = len(matching_words) / len(quote_words)
        return match_ratio >= 0.85

    @classmethod
    def verify_answer(cls, answer: ResearchAnswer, contexts: List[TextChunk]) -> ResearchAnswer:
        """Post-processes ResearchAnswer, verifying every claim citation against context chunks."""
        if not answer.claims or not contexts:
            return answer

        chunk_lookup: Dict[str, TextChunk] = {c.chunk_id: c for c in contexts}
        verified_claims: List[Claim] = []

        for claim in answer.claims:
            if not claim.citation:
                verified_claims.append(claim)
                continue

            cit = claim.citation
            target_chunk = chunk_lookup.get(cit.chunk_id)

            if not target_chunk:
                # Attempt lookup by doc_name and page_number if chunk_id missed
                matching_chunks = [
                    c for c in contexts if c.doc_name == cit.doc_name and c.page_number == cit.page_number
                ]
                target_chunk = matching_chunks[0] if matching_chunks else None

            if target_chunk and cls.verify_quote_in_text(cit.exact_verbatim_quote, target_chunk.text):
                # Quote verified cleanly
                verified_claims.append(claim)
            else:
                logger.warning(
                    f"Citation verification failed for claim {claim.claim_id}: Quote '{cit.exact_verbatim_quote[:40]}...' "
                    f"not found in target chunk {cit.chunk_id}. Purging citation tag."
                )
                # Purge invalid citation tag
                verified_claims.append(
                    Claim(
                        claim_id=claim.claim_id,
                        statement=claim.statement,
                        citation=None,
                    )
                )

        return ResearchAnswer(
            summary_answer=answer.summary_answer,
            claims=verified_claims,
            has_sufficient_evidence=answer.has_sufficient_evidence,
        )
