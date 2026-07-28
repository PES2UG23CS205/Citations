from typing import List, Tuple
from src.schemas.chunk import TextChunk
from src.schemas.citation import ResearchAnswer
from src.utils.logger import logger


class GuardrailEngine:
    """Enforces minimum relevance score thresholds and out-of-scope refusal logic."""

    STANDARD_REFUSAL_MESSAGE = "The provided sources do not contain sufficient evidence to answer this question."

    def __init__(self, rerank_threshold: float = 0.35):
        self.rerank_threshold = rerank_threshold

    def evaluate_retrieval_confidence(
        self, retrieved_chunks: List[Tuple[TextChunk, float]]
    ) -> bool:
        """Evaluates whether retrieved chunks meet the minimum relevance threshold."""
        if not retrieved_chunks:
            return False

        top_score = max(score for _, score in retrieved_chunks)
        if top_score < self.rerank_threshold:
            logger.info(
                f"Top retrieval score ({top_score:.3f}) is below confidence threshold ({self.rerank_threshold}). Triggering refusal."
            )
            return False

        return True

    def process_guardrails(
        self,
        query: str,
        retrieved_chunks: List[Tuple[TextChunk, float]],
        synthesized_answer: ResearchAnswer,
    ) -> ResearchAnswer:
        """Applies refusal guardrails to synthesized answer based on score confidence and LLM flags."""
        is_confident = self.evaluate_retrieval_confidence(retrieved_chunks)

        if not is_confident or not synthesized_answer.has_sufficient_evidence:
            logger.info(f"Guardrail triggered refusal for query: '{query}'.")
            return ResearchAnswer(
                summary_answer=self.STANDARD_REFUSAL_MESSAGE,
                claims=[],
                has_sufficient_evidence=False,
            )

        return synthesized_answer
