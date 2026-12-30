from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from tavily import TavilyClient

from src.agentic.config import TAVILY_API_KEY

_client: TavilyClient | None = None

LAST_WEB_TOOL_SOURCES: list[dict[str, Any]] = []


def get_client() -> TavilyClient:
    global _client
    if _client is None:
        if not TAVILY_API_KEY:
            raise RuntimeError(
                "TAVILY_API_KEY manquante. Ajoute-la dans ton fichier .env "
                "(voir https://app.tavily.com/ pour obtenir une clé gratuite)."
            )
        _client = TavilyClient(api_key=TAVILY_API_KEY)
    return _client


@tool("web_search")
def web_search(query: str, max_results: int = 4) -> str:
    """
    Recherche des informations actuelles sur le Web (actualités, nouvelles
    versions de bibliothèques, comparatifs, informations absentes de la
    documentation interne).

    À utiliser quand la question porte sur quelque chose de récent, externe
    au corpus interne, ou quand document_search / sql_search n'ont pas
    suffi à répondre (ex: "Quelle est la dernière version de FastAPI ?",
    "Quelles sont les alternatives à FastAPI en 2026 ?").

    Args:
        query: la requête de recherche web en langage naturel.
        max_results: nombre maximum de résultats à retourner (par défaut 4).

    Returns:
        Un résumé structuré des résultats trouvés, avec leurs URLs sources
        (à citer sous la forme [SOURCE: url]).
    """
    client = get_client()

    try:
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_answer=False,
        )
    except Exception as exc:  # erreurs réseau / clé invalide / quota
        return f"Erreur lors de la recherche web : {exc}"

    results = response.get("results", [])

    global LAST_WEB_TOOL_SOURCES
    LAST_WEB_TOOL_SOURCES = [
        {
            "title": r.get("title"),
            "url": r.get("url"),
            "score": r.get("score"),
            "tool": "web_search",
        }
        for r in results
    ]

    if not results:
        return "Aucun résultat Web pertinent n'a été trouvé pour cette requête."

    parts = []
    for i, r in enumerate(results, start=1):
        content = (r.get("content") or "").strip()
        parts.append(
            f"===== RESULTAT WEB {i} =====\n"
            f"Titre: {r.get('title')}\n"
            f"URL: {r.get('url')}\n\n"
            f"Contenu:\n{content}\n"
        )

    return "\n".join(parts)


def get_last_web_sources() -> list[dict[str, Any]]:
    """Retourne les sources (URLs) utilisées lors du dernier appel à l'outil."""
    return list(LAST_WEB_TOOL_SOURCES)
