from __future__ import annotations

from pydantic import BaseModel, Field

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.agentic.state import AgentState

_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)


class ReviewVerdict(BaseModel):
    approved: bool = Field(
        description="True si la réponse est cohérente, non contradictoire, et "
        "bien supportée par les résultats fournis. False sinon."
    )
    feedback: str = Field(
        description="Si approved=False, explique précisément le problème "
        "(contradiction, chiffre non supporté, affirmation inventée) pour "
        "guider la correction. Vide si approved=True."
    )


_reviewer_llm = _llm.with_structured_output(ReviewVerdict)

_REVIEW_PROMPT = """Tu es un agent de relecture critique (Reflection) dans un
système RAG agentique. Tu dois vérifier la réponse brouillon ci-dessous,
PAS re-répondre à la question toi-même.

Question : {question}

Résultats bruts obtenus par les agents spécialisés :
--- Documents ---
{doc_result}
--- SQL ---
{sql_result}
--- Web ---
{web_result}

Réponse brouillon à vérifier :
{draft_answer}

Vérifie strictement, dans cet ordre :
1. CONTRADICTION D'ABSTENTION (la plus fréquente et la plus grave) : la
   réponse contient-elle la phrase "Je ne trouve pas suffisamment
   d'informations" ET du contenu de réponse après celle-ci (détails, code,
   étapes, chiffres) ? Si OUI → approved=False, feedback="La réponse
   affirme ne rien trouver puis donne quand même une réponse détaillée :
   contradiction d'abstention à supprimer. Garder uniquement la réponse
   détaillée, qui est supportée par les résultats."
2. Chaque chiffre ou affirmation factuelle de la réponse brouillon est-il
   bien présent dans les résultats bruts ci-dessus (pas d'invention) ?
3. La réponse mélange-t-elle deux notions différentes (ex: nombre de
   chunks vs nombre de documents) ?

Rends ton verdict."""


def reviewer_node(state: AgentState) -> dict:
    question = state.get("original_question", state.get("question", ""))
    draft_answer = state.get("final_answer", "")

    prompt = _REVIEW_PROMPT.format(
        question=question,
        doc_result=state.get("doc_result") or "(aucun)",
        sql_result=state.get("sql_result") or "(aucun)",
        web_result=state.get("web_result") or "(aucun)",
        draft_answer=draft_answer,
    )

    verdict = _reviewer_llm.invoke([SystemMessage(content=prompt)])

    trace_entry = {
        "agent": "reviewer",
        "action": "review",
        "approved": verdict.approved,
        "feedback": verdict.feedback,
    }

    return {
        "needs_revision": not verdict.approved,
        "revision_feedback": verdict.feedback,
        "trace": state.get("trace", []) + [trace_entry],
    }


MAX_REVISIONS = 1


def route_from_reviewer(state: AgentState) -> str:
    """
    Fonction de routage conditionnel : nombre de tentatives de correction
    limité par MAX_REVISIONS (pour éviter une boucle infinie entre
    synthèse et relecture).
    """
    if state.get("needs_revision") and state.get("revision_count", 0) < MAX_REVISIONS:
        return "revise"
    return "end"
