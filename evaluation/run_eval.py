import glob
import json
import os
import time
from typing import Any, Dict, List

from src.config import get_settings
from src.engine.guardrails import GuardrailEngine
from src.engine.synthesizer import GeminiSynthesizer
from src.engine.verifier import CitationVerifier
from src.ingestion.chunker import TextChunker
from src.ingestion.parser import DocumentParser
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.hybrid_reranker import HybridReranker
from src.retrieval.vector_store import VectorStoreManager
from src.schemas.chunk import TextChunk
from src.utils.logger import logger


def run_benchmark_eval() -> Dict[str, Any]:
    """Runs automated benchmark evaluation suite and computes quantitative metrics."""
    logger.info("Initializing Evaluation Suite...")

    vector_store = VectorStoreManager(collection_name="eval_corpus")
    vector_store.clear()
    bm25_retriever = BM25Retriever()
    chunker = TextChunker()
    hybrid_reranker = HybridReranker()
    synthesizer = GeminiSynthesizer()
    verifier = CitationVerifier()
    guardrail_engine = GuardrailEngine()

    # 1. Ingest Sample Corpus
    sample_files = glob.glob("data/sample_corpus/*.*")
    if not sample_files:
        raise FileNotFoundError("No sample files found in data/sample_corpus/")

    all_chunks: List[TextChunk] = []
    for sfile in sample_files:
        parse_res = DocumentParser.parse_file(sfile)
        chunks = chunker.chunk_document(parse_res)
        vector_store.add_chunks(chunks)
        all_chunks.extend(chunks)

    bm25_retriever.build_index(all_chunks)
    logger.info(f"Ingested {len(all_chunks)} chunks for evaluation.")

    # 2. Load Benchmark Questions
    benchmark_file = "evaluation/benchmark_questions.json"
    with open(benchmark_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    total_questions = len(questions)
    retrieval_hits = 0
    in_scope_total = 0
    refusal_hits = 0
    refusal_total = 0
    valid_citations = 0
    total_claims = 0
    latencies: List[float] = []

    results_detail = []

    print("\n" + "=" * 80)
    print(" 🚀 RUNNING AUTOMATED BENCHMARK EVALUATION SUITE")
    print("=" * 80)

    for idx, q in enumerate(questions, start=1):
        q_id = q["id"]
        q_text = q["question"]
        should_refuse = q["should_refuse"]
        expected_doc = q.get("expected_document")

        start = time.time()

        # Pipeline execution
        dense_res = vector_store.similarity_search(q_text, top_k=25)
        sparse_res = bm25_retriever.search(q_text, top_k=25)
        fused = hybrid_reranker.fuse_and_rerank(q_text, dense_res, sparse_res, top_k=5)
        contexts = [c for c, _s in fused]

        raw_ans = synthesizer.generate_answer(q_text, contexts)
        ver_ans = verifier.verify_answer(raw_ans, contexts)
        final_ans = guardrail_engine.process_guardrails(q_text, fused, ver_ans)

        elapsed = time.time() - start
        latencies.append(elapsed)

        # Evaluate Retrieval Precision@5
        if not should_refuse:
            in_scope_total += 1
            retrieved_docs = [c.doc_name for c in contexts]
            if expected_doc and expected_doc in retrieved_docs:
                retrieval_hits += 1

            # Evaluate Citation Attribution
            for claim in final_ans.claims:
                total_claims += 1
                if claim.citation is not None:
                    valid_citations += 1

        # Evaluate Out-of-Scope Refusal
        else:
            refusal_total += 1
            if not final_ans.has_sufficient_evidence:
                refusal_hits += 1

        status_str = "PASS"
        if should_refuse and final_ans.has_sufficient_evidence:
            status_str = "FAIL (Failed Refusal)"
        elif not should_refuse and not final_ans.has_sufficient_evidence:
            status_str = "FAIL (False Refusal)"

        print(f"[{idx}/{total_questions}] {q_id}: {q_text[:50]}... -> {status_str} ({elapsed:.2f}s)")

        results_detail.append({
            "id": q_id,
            "question": q_text,
            "refused": not final_ans.has_sufficient_evidence,
            "status": status_str,
            "latency_sec": round(elapsed, 2)
        })

    # Summary Metrics
    precision_k = (retrieval_hits / in_scope_total) if in_scope_total else 1.0
    refusal_rate = (refusal_hits / refusal_total) if refusal_total else 1.0
    citation_accuracy = (valid_citations / total_claims) if total_claims else 1.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    metrics = {
        "Retrieval Precision@5": round(precision_k, 3),
        "Citation Attribution Accuracy": round(citation_accuracy, 3),
        "Out-of-Scope Refusal Rate": round(refusal_rate, 3),
        "Average E2E Latency (s)": round(avg_latency, 2),
        "Total Test Questions": total_questions
    }

    print("\n" + "=" * 80)
    print(" 📊 EVALUATION SUMMARY BENCHMARK METRICS")
    print("=" * 80)
    for k, v in metrics.items():
        print(f" • {k:<32}: {v}")
    print("=" * 80 + "\n")

    # Save metrics output file
    output_path = "evaluation/eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "details": results_detail}, f, indent=2)

    logger.info(f"Evaluation metrics written to {output_path}")
    return metrics


if __name__ == "__main__":
    run_benchmark_eval()
