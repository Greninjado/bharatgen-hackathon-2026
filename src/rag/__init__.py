"""
Track 2: Read, Then Retrieve
==============================
RAG pipeline: takes Patram's parsed output, embeds it, stores in vector DB,
and answers questions across multiple documents.

Requires: chromadb, sentence-transformers (pip install -r requirements.txt)
"""
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _load_rag():
    """Lazy import to avoid hard dependency at package load time."""
    from .rag_pipeline import DocumentRAG
    return DocumentRAG


# Lazy module-level access
class _LazyDocumentRAG:
    """Lazy wrapper — loads heavy deps only when instantiated."""
    def __new__(cls, *args, **kwargs):
        cls_impl = _load_rag()
        return cls_impl(*args, **kwargs)


DocumentRAG = _LazyDocumentRAG


def get_rag():
    """Get a DocumentRAG instance (loads deps on first call)."""
    return _load_rag()()
