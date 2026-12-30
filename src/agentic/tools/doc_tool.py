from __future__ import annotations

from threading import Lock
from typing import Any

from langchain_core.tools import tool

from src.retrieval.semantic_retriever import SemanticRetriever
from src.rag.context_builder import build_context

_retriever_lock = Lock()
_retriever_instance: SemanticRetriever | None = None


def get_retriever() -> SemanticRetriever:
    """Charge le SemanticRetriever une seule fois (singleton paresseux)."""
    global _retriever_instance
    with _retriever_lock:
        if _retriever_instance is None:
            print("[doc_tool] Initialisation du SemanticRetriever (une seule fois)...")
            _retriever_instance = SemanticRetriever()
    return _retriever_instance


LAST_DOC_TOOL_SOURCES: list[dict[str, Any]] = []


@tool("document_search", return_direct=False)
def document_search(query: str, top_k: int = 5) -> str:
    """
    Recherche des informations dans la documentation technique interne
    (FastAPI, exceptions Python, spécification OpenAPI) grâce à un
    retrieval sémantique (embeddings + FAISS).

    À utiliser quand la question porte sur l'utilisation d'une technologie
    documentée en interne (ex: "Comment déclarer un paramètre de chemin
    dans FastAPI ?", "Quelles sont les exceptions Python intégrées ?").

    Args:
        query: la question ou la requête de recherche en langage naturel.
        top_k: nombre de passages à retourner (par défaut 5).

    Returns:
        Un contexte documentaire structuré (DOCUMENT 1, DOCUMENT 2, ...)
        avec les identifiants de chunk à citer sous la forme [SOURCE: chunk_id].
    """
    retriever = get_retriever()
    results = retriever.search(query, top_k=top_k)

    global LAST_DOC_TOOL_SOURCES
    LAST_DOC_TOOL_SOURCES = [
        {
            "chunk_id": r.get("chunk_id"),
            "document_title": r.get("document_title"),
            "filename": r.get("metadata", {}).get("filename"),
            "score": r.get("score"),
            "tool": "document_search",
        }
        for r in results
    ]

    if not results:
        return (
            "Aucun passage pertinent n'a été trouvé dans la documentation "
            "interne pour cette requête."
        )

    return build_context(results)


def get_last_doc_sources() -> list[dict[str, Any]]:
    """Retourne les sources (chunks) utilisées lors du dernier appel à l'outil."""
    return list(LAST_DOC_TOOL_SOURCES)