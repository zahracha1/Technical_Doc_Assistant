"""
query_expander.py — Expansion de requêtes pour améliorer le recall
Deux stratégies :
  1. Synonym expansion  : ajoute des synonymes techniques (sans LLM, rapide)
  2. HyDE lite          : génère un mini-document hypothétique via Ollama
"""
import requests
import re


# ── 1. Expansion par synonymes (sans LLM, règles manuelles) ──────────
TECH_SYNONYMS = {
    "url"         : ["query parameter", "path parameter", "endpoint", "route"],
    "send"        : ["pass", "transmit", "include", "provide"],
    "get"         : ["retrieve", "fetch", "obtain", "read"],
    "error"       : ["exception", "HTTPException", "status code", "raise"],
    "validate"    : ["check", "verify", "constrain", "type hint", "Pydantic"],
    "authenticate": ["auth", "OAuth2", "JWT", "token", "security"],
    "deploy"      : ["run", "serve", "launch", "uvicorn", "production"],
    "define"      : ["declare", "create", "register", "annotate"],
    "method"      : ["GET", "POST", "PUT", "DELETE", "HTTP method", "operation"],
}


def synonym_expand(query: str, max_expansions: int = 3) -> str:
    """
    Ajoute des synonymes techniques à la query.
    Exemple :
        "How can I send data via URL?"
        → "How can I send data via URL? [pass transmit query parameter]"
    """
    words  = query.lower().split()
    extras = []

    for word in words:
        clean = re.sub(r"[^a-z]", "", word)
        if clean in TECH_SYNONYMS:
            extras.extend(TECH_SYNONYMS[clean][:max_expansions])

    if not extras:
        return query

    expansion = " ".join(dict.fromkeys(extras))  # dédupliqué, ordre préservé
    return f"{query} [{expansion}]"


# ── 2. HyDE Lite (via Ollama) ─────────────────────────────────────────
def hyde_expand(
    query: str,
    ollama_url: str = "http://localhost:11434/api/chat",
    model: str = "qwen3:1.7b",
    max_tokens: int = 150,
) -> str:
    """
    Génère un court passage hypothétique qui RÉPONDRAIT à la question,
    puis concatène ce passage à la query originale avant l'embedding.
    Cela aligne l'embedding de la query avec l'espace des chunks.

    Si Ollama n'est pas disponible, retourne la query inchangée.
    """
    prompt = (
        f"Write a short technical documentation excerpt (2-3 sentences) "
        f"that directly answers this question. Use technical terms. "
        f"Question: {query}\nExcerpt:"
    )
    try:
        resp = requests.post(
            ollama_url,
            json={
                "model"  : model,
                "messages": [{"role": "user", "content": prompt}],
                "stream" : False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            },
            timeout=15,
        )
        resp.raise_for_status()
        hypothesis = resp.json()["message"]["content"].strip()
        return f"{query}\n\n{hypothesis}"
    except Exception:
        # Fallback silencieux : ne pas bloquer le pipeline
        return query