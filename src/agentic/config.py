"""
Charge le fichier .env UNE SEULE FOIS pour tout le module agentic.

Importer ce module (même sans utiliser directement ses variables) suffit
à garantir que os.getenv(...) fonctionne partout ailleurs dans le projet.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv


load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
SQL_DB_PATH = os.getenv("SQL_DB_PATH", "data/sql/technical_docs.db")
