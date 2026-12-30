from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL, SQL_DB_PATH

DB_PATH = Path(SQL_DB_PATH)

SCHEMA_DESCRIPTION = """
Schéma de la base (SQLite) :

sources(id INTEGER PK, name TEXT, license TEXT, base_url TEXT)
documents(id INTEGER PK, document_id TEXT, title TEXT, format TEXT,
          filename TEXT, source_id INTEGER FK -> sources.id)
chunks(id INTEGER PK, chunk_id TEXT, chunk_index INTEGER,
       content_length INTEGER, avg_relevance_score REAL,
       document_id INTEGER FK -> documents.id)

Relations :
  sources (1) --< documents (1) --< chunks
"""

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|PRAGMA)\b",
    re.IGNORECASE,
)


class UnsafeSQLError(ValueError):
    """Levée quand la requête générée n'est pas une lecture seule sûre."""


def _is_safe_select(sql: str) -> bool:
    cleaned = sql.strip().rstrip(";")
    if not re.match(r"^\s*SELECT\b", cleaned, re.IGNORECASE):
        return False
    if _FORBIDDEN_KEYWORDS.search(cleaned):
        return False
    if ";" in cleaned:  
        return False
    return True


def _generate_sql(question: str) -> str:
    """Utilise le LLM pour transformer la question en une requête SELECT."""
    llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    prompt = f"""Tu es un générateur de requêtes SQL SQLite en LECTURE SEULE.

{SCHEMA_DESCRIPTION}

Règles strictes :
- Génère UNIQUEMENT une requête SELECT (jointures, WHERE, GROUP BY, agrégations autorisés).
- INTERDICTION ABSOLUE de INSERT, UPDATE, DELETE, DROP, ALTER ou toute écriture.
- Ne génère qu'UNE SEULE requête, sans point-virgule final, sans explication, sans balises markdown.
- Si la question ne peut pas être traduite en SQL avec ce schéma, réponds exactement : NO_QUERY

Question : {question}

Requête SQL :"""

    response = llm.invoke(prompt)
    sql = response.content.strip()
    # Nettoyage : retire d'éventuels blocs ```sql ... ```
    sql = re.sub(r"^```sql\s*|```$", "", sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    return sql


def _execute_readonly(sql: str) -> list[tuple]:
    """Exécute la requête sur une connexion SQLite strictement en lecture seule."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Base SQL introuvable à {DB_PATH}. "
            "Lance d'abord : python -m src.sql_db.seed_data"
        )

    # mode=ro : SQLite refuse toute écriture au niveau du driver, même si
    # la requête passait le filtre _is_safe_select par erreur.
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        return columns, rows
    finally:
        conn.close()


def _format_result(columns: list[str], rows: list[tuple], max_rows: int = 30) -> str:
    if not rows:
        return "La requête SQL n'a retourné aucun résultat."

    header = " | ".join(columns)
    lines = [header, "-" * len(header)]
    for row in rows[:max_rows]:
        lines.append(" | ".join(str(v) for v in row))

    footer = ""
    if len(rows) > max_rows:
        footer = f"\n... ({len(rows) - max_rows} lignes supplémentaires non affichées)"

    return "\n".join(lines) + footer


@tool("sql_search")
def sql_search(question: str) -> str:
    """
    Interroge la base de données SQL relationnelle du projet (sources,
    documents, chunks avec leurs métadonnées : format, longueur, score de
    pertinence moyen, licence de la source, etc.).

    À utiliser pour des questions FACTUELLES/STRUCTURÉES sur le corpus
    lui-même, par exemple :
      - "Combien de documents proviennent de la documentation FastAPI ?"
      - "Quels sont les chunks avec le score de pertinence moyen le plus élevé ?"
      - "Liste les documents groupés par format."
      - "Quelle est la licence de la source du document X ?"

    Ne sert PAS à chercher le contenu technique lui-même (utiliser
    document_search pour ça) : cet outil ne connaît que les métadonnées
    structurées (titres, formats, scores, licences), pas le texte des chunks.

    Args:
        question: question en langage naturel sur les métadonnées du corpus.

    Returns:
        Le résultat de la requête SQL générée automatiquement (lecture seule),
        sous forme de tableau texte, précédé de la requête SQL exécutée
        (pour la traçabilité).
    """
    sql = _generate_sql(question)

    if sql.strip().upper() == "NO_QUERY":
        return (
            "Cette question ne peut pas être traduite en requête SQL avec "
            "le schéma disponible (sources, documents, chunks)."
        )

    if not _is_safe_select(sql):
        raise UnsafeSQLError(
            f"Requête générée rejetée car non conforme à la politique lecture seule : {sql}"
        )

    columns, rows = _execute_readonly(sql)
    formatted = _format_result(columns, rows)

    return f"Requête SQL exécutée (lecture seule) :\n{sql}\n\nRésultat :\n{formatted}"
