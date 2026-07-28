import sys
import os

# Ensure root workspace is in Python path for module resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import glob
from pathlib import Path
import streamlit as st

# Direct pipeline imports for standalone Streamlit execution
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

st.set_page_config(
    page_title="AI Research Agent (with Citations)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize Session State Singletons
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager()
    st.session_state.bm25_retriever = BM25Retriever()
    st.session_state.all_chunks = []
    st.session_state.ingested_files = []

vector_store: VectorStoreManager = st.session_state.vector_store
bm25_retriever: BM25Retriever = st.session_state.bm25_retriever
chunker = TextChunker()
hybrid_reranker = HybridReranker()
synthesizer = GeminiSynthesizer()
verifier = CitationVerifier()
guardrail_engine = GuardrailEngine()

# --- SIDEBAR ---
with st.sidebar:
    st.title("🔬 AI Research Agent")
    st.caption("Advanced Track: Sentence-Level Citations")
    st.markdown("---")

    st.subheader("1. Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload Source Documents (PDF, DOCX, TXT, MD)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.ingested_files:
                with st.spinner(f"Ingesting '{file.name}'..."):
                    # Save temporarily
                    tmp_dir = Path("data/temp")
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    tmp_path = tmp_dir / file.name
                    with open(tmp_path, "wb") as f:
                        f.write(file.read())

                    try:
                        parse_res = DocumentParser.parse_file(tmp_path)
                        parse_res.file_name = file.name
                        for p in parse_res.pages:
                            p.file_name = file.name

                        chunks = chunker.chunk_document(parse_res)
                        vector_store.add_chunks(chunks)
                        st.session_state.all_chunks.extend(chunks)
                        bm25_retriever.build_index(st.session_state.all_chunks)
                        st.session_state.ingested_files.append(file.name)
                        st.success(f"Indexed {len(chunks)} chunks from '{file.name}'")
                    except Exception as e:
                        st.error(f"Error parsing '{file.name}': {str(e)}")

    st.markdown("---")
    st.subheader("2. Pre-Loaded Benchmark Corpus")
    if st.button("🚀 Load Pre-Loaded Sample Corpus", use_container_width=True):
        sample_files = glob.glob("data/sample_corpus/*.*")
        if sample_files:
            for sfile in sample_files:
                fname = os.path.basename(sfile)
                if fname not in st.session_state.ingested_files:
                    parse_res = DocumentParser.parse_file(sfile)
                    chunks = chunker.chunk_document(parse_res)
                    vector_store.add_chunks(chunks)
                    st.session_state.all_chunks.extend(chunks)
                    st.session_state.ingested_files.append(fname)
            bm25_retriever.build_index(st.session_state.all_chunks)
            st.success(f"Loaded {len(st.session_state.ingested_files)} sample documents!")
        else:
            st.warning("No sample files found in data/sample_corpus/")

    st.markdown("---")
    st.subheader("3. Indexing Status")
    st.metric("Documents Ingested", len(st.session_state.ingested_files))
    st.metric("Total Text Chunks", len(st.session_state.all_chunks))

    if st.session_state.ingested_files:
        st.write("**Indexed Files:**")
        for f in st.session_state.ingested_files:
            st.text(f"• {f}")


# --- MAIN INTERFACE ---
st.title("📄 Zero-Hallucination Research Assistant")
st.markdown(
    "Ask natural language research questions over your uploaded corpus. Every claim sentence is deterministically attributed to source passage quotes."
)

query = st.text_input(
    "Enter your research question:",
    placeholder="e.g., What was Acme Corporation's Q3 revenue growth and operating margin?",
)

col1, col2 = st.columns([1, 4])
with col1:
    top_k_select = st.slider("Top Passages (K)", min_value=1, max_value=10, value=5)

if st.button("🔍 Synthesize Cited Answer", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Please enter a research question.")
    elif not st.session_state.all_chunks:
        st.error("Please upload documents or click 'Load Pre-Loaded Sample Corpus' first.")
    else:
        with st.spinner("Retrieving, reranking, and synthesizing answer with Gemini..."):
            settings = get_settings()
            
            # 1. Retrieval
            dense_res = vector_store.similarity_search(query, top_k=25)
            sparse_res = bm25_retriever.search(query, top_k=25)

            # 2. Hybrid RRF Fusion
            fused = hybrid_reranker.fuse_and_rerank(query, dense_res, sparse_res, top_k=top_k_select)
            context_chunks = [c for c, _s in fused]

            # 3. LLM Synthesis
            raw_answer = synthesizer.generate_answer(query, context_chunks)

            # 4. Verifier
            verified_answer = verifier.verify_answer(raw_answer, context_chunks)

            # 5. Guardrails
            final_answer = guardrail_engine.process_guardrails(query, fused, verified_answer)

        st.markdown("---")

        if not final_answer.has_sufficient_evidence:
            st.error("⚠️ Insufficient Evidence / Out of Scope")
            st.info(final_answer.summary_answer)
        else:
            st.subheader("Synthesized Research Answer")
            st.write(final_answer.summary_answer)

            st.markdown("---")
            st.subheader("Sentence-Level Claims & Verified Citations")

            for claim in final_answer.claims:
                with st.container():
                    c_text = f"**Claim {claim.claim_id}:** {claim.statement}"
                    if claim.citation:
                        cit = claim.citation
                        c_text += f" &nbsp; `[Doc: {cit.doc_name} | Page {cit.page_number}]`"
                        st.markdown(c_text)
                        
                        with st.expander(f"📍 View Source Verbatim Quote ({cit.chunk_id})"):
                            st.caption(f"**Document:** {cit.doc_name} (Page {cit.page_number})")
                            st.info(f'"{cit.exact_verbatim_quote}"')
                    else:
                        c_text += " &nbsp; *(General context summary)*"
                        st.markdown(c_text)
