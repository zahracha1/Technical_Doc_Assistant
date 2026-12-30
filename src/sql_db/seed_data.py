"""
Peuple la base SQL (data/sql/technical_docs.db) à partir des données
RÉELLES du projet :
    - data/processed/documents.json
    - data/processed/chunks.json
    - data/evaluation/relevance_judgments_completed.csv (score moyen par chunk)

Usage :
    python -m src.sql_db.seed_data
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.sql_db.models import Base, Chunk, Document, Source, get_engine, get_session_factory

DOCUMENTS_PATH = Path("data/processed/documents.json")
CHUNKS_PATH = Path("data/processed/chunks.json")
JUDGMENTS_PATH = Path("data/evaluation/relevance_judgments_completed.csv")
DB_PATH = "data/sql/technical_docs.db"

def guess_source(document: dict) -> tuple[str, str, str | None]:
    """Devine la source logique d'un document à partir de son chemin/format.

    Noms volontairement courts et "naturels" (ex: "FastAPI" plutôt que
    "FastAPI Documentation") car le SQL agent génère ses requêtes WHERE
    name = '...' à partir du nom tel que mentionné dans la question de
    l'utilisateur -> un nom plus simple = moins d'erreurs de correspondance
    pour un petit LLM local.
    """
    path = str(document.get("source", "")).lower()
    if "fastapi" in path:
        return ("FastAPI", "MIT", "https://fastapi.tiangolo.com/")
    if "exceptions" in path:
        return ("Python", "PSF License", "https://docs.python.org/3/library/exceptions.html")
    if "tutorial" in path and document.get("format") == "html":
        return ("Python", "PSF License", "https://docs.python.org/3/tutorial/index.html")
    if "users_api" in path or document.get("format") == "yaml":
        return ("UsersAPI", "Libre", None)
    if document.get("format") == "pdf":
        return ("PythonGuidePDF", "Libre", None)
    return ("Autre", "Inconnue", None)


def load_avg_relevance_by_chunk() -> dict[str, float]:
    """Moyenne du relevance_score (0-3) par chunk_id, si le fichier existe."""
    if not JUDGMENTS_PATH.exists():
        return {}

    totals: dict[str, list[float]] = defaultdict(list)
    with open(JUDGMENTS_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            chunk_id = row.get("chunk_id")
            score = row.get("relevance_score")
            if chunk_id and score not in (None, ""):
                totals[chunk_id].append(float(score))

    return {cid: sum(vals) / len(vals) for cid, vals in totals.items()}


def seed():
    documents = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    avg_relevance = load_avg_relevance_by_chunk()

    engine = get_engine(DB_PATH)
    Base.metadata.drop_all(engine)   # repart propre à chaque exécution du seed
    Base.metadata.create_all(engine)

    Session = get_session_factory(engine)
    with Session() as session:
        # 1) Sources (dédupliquées)
        sources_cache: dict[str, Source] = {}

        def get_or_create_source(name: str, license_: str | None, base_url: str | None) -> Source:
            if name in sources_cache:
                return sources_cache[name]
            src = Source(name=name, license=license_, base_url=base_url)
            session.add(src)
            session.flush()  # pour obtenir src.id
            sources_cache[name] = src
            return src

        # 2) Documents
        documents_cache: dict[str, Document] = {}
        for doc in documents:
            source_name, license_, base_url = guess_source(doc)
            source = get_or_create_source(source_name, license_, base_url)

            document_row = Document(
                document_id=doc["document_id"],
                title=doc.get("title", "Sans titre"),
                format=doc.get("format", "inconnu"),
                filename=Path(str(doc.get("source", ""))).name,
                source_id=source.id,
            )
            session.add(document_row)
            session.flush()
            documents_cache[doc["document_id"]] = document_row

        # 3) Chunks
        for chunk in chunks:
            parent_doc = documents_cache.get(chunk["document_id"])
            if parent_doc is None:
                continue  # chunk orphelin : ne devrait pas arriver

            chunk_row = Chunk(
                chunk_id=chunk["chunk_id"],
                chunk_index=chunk.get("chunk_index", 0),
                content_length=len(chunk.get("content", "")),
                avg_relevance_score=avg_relevance.get(chunk["chunk_id"]),
                document_id=parent_doc.id,
            )
            session.add(chunk_row)

        session.commit()

    print(f"Base SQL créée : {DB_PATH}")
    print(f" - {len(sources_cache)} sources")
    print(f" - {len(documents_cache)} documents")
    print(f" - {len(chunks)} chunks")


if __name__ == "__main__":
    seed()
