"""
Secure Agentic AI — Retrieval Agent
======================================
Searches the FAISS vector index for relevant documents.
Retrieves top-k documents based on semantic similarity.
"""

from tools.vectorstore import load_index, index_exists


# Global vectorstore cache to avoid reloading
_vectorstore_cache = None


def _get_vectorstore():
    """Get or initialize the FAISS vectorstore (cached)."""
    global _vectorstore_cache

    if _vectorstore_cache is None:
        if not index_exists():
            raise RuntimeError(
                "FAISS index not found. Please build the index first."
            )
        _vectorstore_cache = load_index()

    return _vectorstore_cache


def set_vectorstore(vectorstore):
    """Set the vectorstore instance (used during app initialization).

    Args:
        vectorstore: An initialized FAISS vectorstore instance.
    """
    global _vectorstore_cache
    _vectorstore_cache = vectorstore


def retrieval_agent(state: dict) -> dict:
    """Search FAISS index for documents relevant to the user's query.

    Performs semantic similarity search and returns the top-k
    most relevant documents with their metadata.

    Args:
        state: Current agent state containing:
            - query: User's question
            - query_intent: Classified intent from planner

    Returns:
        Updated state with retrieved_docs field.
    """
    query = state.get("query", "")

    if not query.strip():
        return {
            **state,
            "retrieved_docs": [],
        }

    try:
        vectorstore = _get_vectorstore()

        # Retrieve top-k documents with similarity scores
        docs_with_scores = vectorstore.similarity_search_with_score(
            query, k=15
        )

        # Convert to serializable format
        retrieved_docs = []
        for doc, score in docs_with_scores:
            retrieved_docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": float(score),
            })

        return {
            **state,
            "retrieved_docs": retrieved_docs,
        }

    except Exception as e:
        print(f"⚠ Retrieval agent error: {e}")
        return {
            **state,
            "retrieved_docs": [],
        }
