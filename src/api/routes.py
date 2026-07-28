import os
import tempfile
import time
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from src.config import get_settings
from src.engine.guardrails import GuardrailEngine
from src.engine.synthesizer import GeminiSynthesizer
from src.engine.verifier import CitationVerifier
from src.ingestion.chunker import TextChunker
from src.ingestion.parser import DocumentParser, UnsupportedFormatError
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.hybrid_reranker import HybridReranker
from src.retrieval.vector_store import VectorStoreManager
from src.schemas.api import QueryRequest, QueryResponse, UploadResponse
from src.schemas.base import BaseResponse
from src.schemas.chunk import TextChunk
from src.utils.logger import logger

router = APIRouter(prefix="/api/v1", tags=["Research Agent"])

# Pipeline Singletons
vector_store = VectorStoreManager()
bm25_retriever = BM25Retriever()
all_chunks_registry: List[TextChunk] = []

chunker = TextChunker()
hybrid_reranker = HybridReranker()
synthesizer = GeminiSynthesizer()
verifier = CitationVerifier()
guardrail_engine = GuardrailEngine()


@router.get("/health", response_model=BaseResponse)
async def health_check():
    """Health check status endpoint."""
    return BaseResponse(
        success=True,
        message=f"Research Agent API running. Indexed chunks: {len(all_chunks_registry)}"
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Uploads and indexes a PDF, DOCX, TXT, or Markdown document."""
    safe_filename = os.path.basename(file.filename)
    suffix = os.path.splitext(safe_filename)[1].lower()
    if suffix not in DocumentParser.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix}'. Supported: {DocumentParser.SUPPORTED_EXTENSIONS}"
        )

    # Save to temp file for parsing
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        parse_result = DocumentParser.parse_file(tmp_path)
        # Override file_name with safe original uploaded filename
        parse_result.file_name = safe_filename
        for p in parse_result.pages:
            p.file_name = safe_filename

        chunks = chunker.chunk_document(parse_result)
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file contains no extractable text."
            )

        # Index in Vector Store and BM25 Retriever
        vector_store.add_chunks(chunks)
        all_chunks_registry.extend(chunks)
        bm25_retriever.build_index(all_chunks_registry)

        logger.info(f"Ingested file '{safe_filename}': {len(chunks)} chunks indexed.")

        return UploadResponse(
            file_name=safe_filename,
            doc_id=parse_result.doc_id,
            total_pages=parse_result.total_pages,
            chunks_created=len(chunks),
        )

    except UnsupportedFormatError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post("/query", response_model=QueryResponse)
async def query_research_agent(request: QueryRequest):
    """Processes natural language research question and returns cited answer."""
    start_time = time.time()
    query = request.question.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")

    settings = get_settings()
    top_k_vec = settings.top_k_vector
    top_k_rerank = request.top_k or settings.top_k_rerank

    # 1. Retrieval
    dense_results = vector_store.similarity_search(query, top_k=top_k_vec)
    sparse_results = bm25_retriever.search(query, top_k=top_k_vec)

    # 2. Hybrid RRF Fusion & Reranking
    fused_candidates = hybrid_reranker.fuse_and_rerank(
        query=query,
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=top_k_rerank,
    )

    context_chunks = [c for c, _score in fused_candidates]

    # 3. LLM Synthesis
    raw_answer = synthesizer.generate_answer(query, context_chunks)

    # 4. Citation Grounding Verification
    verified_answer = verifier.verify_answer(raw_answer, context_chunks)

    # 5. Refusal Guardrails
    final_answer = guardrail_engine.process_guardrails(
        query=query,
        retrieved_chunks=fused_candidates,
        synthesized_answer=verified_answer,
    )

    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    # Extract unique citations
    sources = [
        claim.citation for claim in final_answer.claims if claim.citation is not None
    ]

    return QueryResponse(
        question=query,
        summary_answer=final_answer.summary_answer,
        claims=final_answer.claims,
        has_sufficient_evidence=final_answer.has_sufficient_evidence,
        latency_ms=elapsed_ms,
        sources=sources,
    )
