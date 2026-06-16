"""
Secure Agentic AI — Vector Store Manager
==========================================
Manages FAISS vector index using HuggingFace embeddings.
Provides build_index() and load_index() functions.
"""

from pathlib import Path
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from tools.utils import get_project_root, ensure_dir


# ──────────────────────────────────────────────
# Embedding Model Configuration
# ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Initialize and return the HuggingFace embedding model.

    Uses sentence-transformers/all-MiniLM-L6-v2 (free, fast, good quality).
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(
    documents: list[Document],
    save_path: Optional[str | Path] = None,
) -> FAISS:
    """Build a FAISS vector index from a list of Documents.

    Embeds all documents using the HuggingFace model and saves
    the index to disk.

    Args:
        documents: List of LangChain Document objects to index.
        save_path: Directory to save the FAISS index.
                   Defaults to <project_root>/indexes/faiss_index/

    Returns:
        The built FAISS vector store.
    """
    if save_path is None:
        save_path = get_project_root() / "indexes" / "faiss_index"
    else:
        save_path = Path(save_path)

    ensure_dir(save_path)
    embeddings = _get_embeddings()

    print(f"[*] Building FAISS index with {len(documents)} documents...")
    print(f"    Embedding model: {EMBEDDING_MODEL_NAME}")

    # Build the index in batches for large datasets
    vectorstore = FAISS.from_documents(documents, embeddings)

    # Save to disk
    vectorstore.save_local(str(save_path))
    print(f"[OK] FAISS index saved to: {save_path}")

    return vectorstore


def load_index(
    save_path: Optional[str | Path] = None,
) -> FAISS:
    """Load a previously built FAISS index from disk.

    Args:
        save_path: Directory containing the saved FAISS index.
                   Defaults to <project_root>/indexes/faiss_index/

    Returns:
        The loaded FAISS vector store.

    Raises:
        FileNotFoundError: If the index directory doesn't exist.
    """
    if save_path is None:
        save_path = get_project_root() / "indexes" / "faiss_index"
    else:
        save_path = Path(save_path)

    if not save_path.exists() or not (save_path / "index.faiss").exists():
        raise FileNotFoundError(
            f"FAISS index not found at: {save_path}. "
            "Run build_index() first to create the index."
        )

    embeddings = _get_embeddings()
    vectorstore = FAISS.load_local(
        str(save_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"[OK] FAISS index loaded from: {save_path}")
    return vectorstore


def index_exists(save_path: Optional[str | Path] = None) -> bool:
    """Check if a FAISS index already exists on disk.

    Args:
        save_path: Directory to check. Defaults to <project_root>/indexes/faiss_index/

    Returns:
        True if the index exists, False otherwise.
    """
    if save_path is None:
        save_path = get_project_root() / "indexes" / "faiss_index"
    else:
        save_path = Path(save_path)

    return save_path.exists() and (save_path / "index.faiss").exists()
