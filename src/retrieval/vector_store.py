from typing import List, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import get_settings
from src.retrieval.embedder import get_embedder, BGEEmbedder
from src.schemas.chunk import TextChunk
from src.utils.logger import logger


class VectorStoreManager:
    """Manages ephemeral in-memory ChromaDB vector collection and similarity search."""

    def __init__(self, collection_name: Optional[str] = None):
        settings = get_settings()
        self.collection_name = collection_name or settings.chroma_collection_name
        self.embedder: BGEEmbedder = get_embedder()

        # Ephemeral in-memory Chroma client
        self.client = chromadb.Client(ChromaSettings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"Initialized ChromaDB collection '{self.collection_name}'.")

    def add_chunks(self, chunks: List[TextChunk]) -> bool:
        """Indexes text chunks along with dense embeddings and metadata into ChromaDB."""
        if not chunks:
            return False

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "doc_name": c.doc_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "token_count": c.token_count,
            }
            for c in chunks
        ]

        embeddings = self.embedder.encode_batch(documents)

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info(f"Indexed {len(chunks)} chunks into ChromaDB collection '{self.collection_name}'.")
        return True

    def similarity_search(self, query: str, top_k: int = 25) -> List[Tuple[TextChunk, float]]:
        """Queries ChromaDB for top-K dense vector similarity matches."""
        if not query.strip() or self.collection.count() == 0:
            return []

        query_embedding = self.embedder.encode_text(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        search_results: List[Tuple[TextChunk, float]] = []

        if not results or not results["ids"] or not results["ids"][0]:
            return []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
            # Convert cosine distance to cosine similarity (1.0 - distance)
            similarity = max(0.0, 1.0 - float(dist))
            chunk = TextChunk(
                chunk_id=chunk_id,
                doc_id=meta.get("doc_id", ""),
                doc_name=meta.get("doc_name", ""),
                page_number=meta.get("page_number", 1),
                chunk_index=meta.get("chunk_index", 1),
                text=doc_text,
                token_count=meta.get("token_count", 0),
            )
            search_results.append((chunk, similarity))

        return search_results

    def clear(self) -> None:
        """Clears all indexed documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
