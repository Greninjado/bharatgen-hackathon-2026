"""
Track 2: Read, Then Retrieve
==============================
RAG pipeline: takes Patram's parsed output, embeds it, stores in vector DB,
and answers questions across multiple documents.
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import hashlib
import logging
from typing import Optional
from ..patram.engine import PatramResult

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class DocumentRAG:
    """RAG system built on Patram document parsing output."""

    def __init__(self, collection_name: str = "bharatgen_docs"):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.Client(Settings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.doc_count = 0

    def index_document(self, doc_id: str, patram_result: PatramResult,
                       metadata: Optional[dict] = None) -> None:
        """Index a Patram-processed document for retrieval."""
        text = patram_result.markdown
        if not text.strip():
            return

        # Chunk into ~500 token segments (roughly 500 words)
        chunks = self._chunk(text, max_words=500)
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"doc_id": doc_id, "chunk": i,
                       **(metadata or {})} for i in range(len(chunks))]

        self.collection.add(
            documents=chunks, embeddings=embeddings.tolist(),
            ids=ids, metadatas=metadatas,
        )
        self.doc_count += 1
        logger.info(f"Indexed doc '{doc_id}' into {len(chunks)} chunks")

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """Retrieve relevant passages for a question."""
        q_emb = self.embedder.encode([question], show_progress_bar=False)[0]
        results = self.collection.query(
            query_embeddings=[q_emb.tolist()], n_results=top_k
        )

        passages = []
        for i in range(len(results["documents"][0])):
            passages.append({
                "text": results["documents"][0][i],
                "score": results["distances"][0][i],
                "doc_id": results["metadatas"][0][i]["doc_id"],
            })
        return passages

    def _chunk(self, text: str, max_words: int = 500) -> list[str]:
        """Split text into chunks of roughly max_words, respecting paragraphs."""
        paragraphs = text.split("\n\n")
        chunks, current = [], ""
        for para in paragraphs:
            if len(current.split()) + len(para.split()) > max_words and current:
                chunks.append(current.strip())
                current = para
            else:
                current += "\n\n" + para if current else para
        if current.strip():
            chunks.append(current.strip())
        return chunks if chunks else [text]

    def get_stats(self) -> dict:
        return {"documents_indexed": self.doc_count,
                "total_chunks": self.collection.count()}
