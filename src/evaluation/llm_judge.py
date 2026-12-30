from __future__ import annotations

from pydantic import BaseModel, Field

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL

_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)


class JudgeVerdict(BaseModel):
    relevance: int = Field(description="0 à 3 : la réponse traite-t-elle bien la question posée ?")
    groundedness: int = Field(
        description="0 à 3 : la réponse s'appuie-t-elle uniquement sur les sources fournies "
        "(0 = aucun rapport, 3 = entièrement et correctement sourcée) ?"
    )
    hallucination_detected: bool = Field(
        description="True si la réponse contient une affirmation/un chiffre non présent dans "
        "les sources fournies."
    )
    comment: str = Field(description="1 phrase expliquant la note.")


_judge_llm = _llm.with_structured_output(JudgeVerdict)

_JUDGE_PROMPT = """Tu es un évaluateur indépendant et rigoureux d'un système RAG.

Question posée : {question}

Sources disponibles qui ont été fournies au système pour répondre :
{sources_text}

Réponse produite par le système à évaluer :
{answer}

Évalue cette réponse selon 2 critères (échelle 0 à 3) :
- relevance : répond-elle vraiment à la question posée ?
- groundedness : chaque affirmation est-elle supportée par les sources listées
  ci-dessus (et non inventée ou tirée de connaissances générales) ?

Indique aussi si tu détectes une hallucination (affirmation non supportée).
Sois strict : une réponse vague ou hors-sujet doit avoir un score bas.
"""


def judge_answer(question: str, answer: str, sources_text: str) -> dict:
    prompt = _JUDGE_PROMPT.format(
        question=question,
        sources_text=sources_text or "(aucune source)",
        answer=answer or "(réponse vide)",
    )
    try:
        verdict = _judge_llm.invoke([SystemMessage(content=prompt)])
        return verdict.model_dump()
    except Exception as exc:
        return {
            "relevance": None,
            "groundedness": None,
            "hallucination_detected": None,
            "comment": f"Erreur du juge LLM : {exc}",
        }
