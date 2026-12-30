from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # Mémoire conversationnelle : LangGraph fusionne automatiquement les
    # nouveaux messages dans l'historique grâce à `add_messages`.
    messages: Annotated[list[BaseMessage], add_messages]

    # Question de l'utilisateur pour le tour courant (peut être reformulée)
    question: str
    original_question: str

    # Décision du superviseur / orchestrateur pour ce tour
    next_agent: str                  # "doc_agent" | "sql_agent" | "web_agent" | "reviewer" | "finish"
    route_reason: str                # justification lisible (traçabilité)

    # Résultats partiels produits par chaque agent spécialisé lors de ce tour
    doc_result: str
    sql_result: str
    web_result: str

    # Réponse finale synthétisée + sources accumulées (traçabilité)
    final_answer: str
    sources: list[dict[str, Any]]

    # Traçabilité complète : journal des actions/observations (exigence CDC)
    trace: list[dict[str, Any]]

    # Contrôle de boucle (reformulation / reflection / limites d'itération)
    iteration: int
    max_iterations: int
    allowed_agents: list[str] | None   # restriction pour l'Étape 8 (comparaison à sources identiques)
    needs_revision: bool
    revision_feedback: str
    revision_count: int
    error: str
