"""
Schéma relationnel SQL du projet (3 tables, 2 clés étrangères).

Thématique : traçabilité du corpus documentaire du RAG lui-même.
    sources    1 ──< documents   (un fournisseur peut avoir plusieurs documents)
    documents  1 ──< chunks      (un document est découpé en plusieurs chunks)

Ce schéma est volontairement un reflet structuré de
data/processed/documents.json et chunks.json : les données sont donc
réellement cohérentes avec le projet (pas de données inventées).
"""

from __future__ import annotations

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


class Source(Base):
    """Fournisseur / provenance d'un document (ex: FastAPI docs, Python docs)."""

    __tablename__ = "sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False, unique=True)   # ex: "FastAPI"
    license = Column(String(255))                              # ex: "MIT"
    base_url = Column(String(500))

    documents = relationship("Document", back_populates="source")


class Document(Base):
    """Un document du corpus (correspond à une entrée de documents.json)."""

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(255), nullable=False, unique=True)  # ex: HTML_PYTHON_EXCEPTIONS_HTML
    title = Column(String(500), nullable=False)
    format = Column(String(20), nullable=False)   # markdown / html / yaml / pdf
    filename = Column(String(500))

    source_id = Column(Integer, ForeignKey("sources.id"), nullable=False)
    source = relationship("Source", back_populates="documents")

    chunks = relationship("Chunk", back_populates="document")


class Chunk(Base):
    """Un chunk indexé (correspond à une entrée de chunks.json)."""

    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chunk_id = Column(String(255), nullable=False, unique=True)  # ex: ..._CHUNK_1
    chunk_index = Column(Integer, nullable=False)
    content_length = Column(Integer, nullable=False)   # nb de caractères
    # score de pertinence moyen observé lors de l'évaluation (peut être NULL)
    avg_relevance_score = Column(Float, nullable=True)

    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    document = relationship("Document", back_populates="chunks")


def get_engine(db_path: str = "data/sql/technical_docs.db"):
    return create_engine(f"sqlite:///{db_path}")


def get_session_factory(engine):
    return sessionmaker(bind=engine)
