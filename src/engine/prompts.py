from typing import List
from src.schemas.chunk import TextChunk


SYSTEM_PROMPT = """You are an expert AI Research Assistant. Your task is to synthesize an answer to the user's research question EXCLUSIVELY based on the provided context passages below.

STRICT RULES & CONSTRAINTS:
1. Base every claim EXCLUSIVELY on the provided context passages. Do NOT use external or parametric knowledge.
2. For EVERY claim or factual sentence you generate, map it to a specific citation containing:
   - doc_name
   - page_number
   - chunk_id
   - exact_verbatim_quote (Must be an EXACT verbatim quote extracted directly from the context passage text).
3. If the provided context passages do NOT contain sufficient information or evidence to answer the question, set `has_sufficient_evidence` to false and state clearly: "The provided sources do not contain sufficient evidence to answer this question."
4. Never invent or hallucinate facts, dates, numbers, or quote text.

RESPONSE FORMAT:
You MUST respond with a valid JSON object strictly matching the following schema:
{
  "summary_answer": "Complete synthesized answer text...",
  "claims": [
    {
      "claim_id": 1,
      "statement": "Sentence statement...",
      "citation": {
        "doc_name": "filename.pdf",
        "page_number": 1,
        "chunk_id": "doc1_p1_c1",
        "exact_verbatim_quote": "exact quote from context..."
      }
    }
  ],
  "has_sufficient_evidence": true
}
"""


def build_gemini_prompt(query: str, contexts: List[TextChunk]) -> str:
    """Formats research query and context chunks into a structured Gemini prompt string."""
    formatted_contexts: List[str] = []
    
    for idx, ctx in enumerate(contexts, start=1):
        block = (
            f"--- CONTEXT PASSAGE [{idx}] ---\n"
            f"Chunk ID: {ctx.chunk_id}\n"
            f"Document Name: {ctx.doc_name}\n"
            f"Page Number: {ctx.page_number}\n"
            f"Text Passage:\n{ctx.text}\n"
        )
        formatted_contexts.append(block)

    context_str = "\n".join(formatted_contexts) if formatted_contexts else "No context passages available."

    user_prompt = (
        f"RESEARCH QUESTION:\n{query}\n\n"
        f"PROVIDED SOURCE CONTEXT PASSAGES:\n"
        f"{context_str}\n\n"
        f"Synthesize a factual research answer and extract citations conforming to the JSON schema."
    )
    return user_prompt
