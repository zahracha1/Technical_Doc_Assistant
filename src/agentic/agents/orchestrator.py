from __future__ import annotations

from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.agentic.state import AgentState

_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)


class RouteDecision(BaseModel):
    next_agent: str = Field(
        description=(
            "L'agent à appeler ensuite. Doit être exactement l'une de ces "
            "valeurs : 'doc_agent', 'sql_agent', 'web_agent', 'finish'. "
            "'finish' signifie qu'on a assez d'informations pour répondre."
        )
    )
    reformulated_question: str = Field(
        description=(
            "La question (éventuellement reformulée/précisée) à transmettre "
            "à l'agent choisi. Si next_agent = 'finish', répéter la question originale."
        )
    )
    reason: str = Field(description="Justification courte de ce choix (1 phrase).")


_router_llm = _llm.with_structured_output(RouteDecision)

_SUPERVISOR_PROMPT = """Tu es l'orchestrateur d'un système RAG agentique multi-sources.

Tu disposes de 3 agents spécialisés :
- doc_agent  : cherche dans la documentation technique interne (FastAPI, Python, OpenAPI).
- sql_agent  : interroge les métadonnées structurées du corpus (base SQL : sources, documents, chunks).
- web_agent  : cherche des informations externes/actuelles sur le Web.

Question de l'utilisateur : {question}

Résultats déjà obtenus lors de ce tour :
- doc_agent : {doc_result}
- sql_agent : {sql_result}
- web_agent : {web_result}

Itération actuelle : {iteration} / {max_iterations}

Consignes :
- Si aucun résultat n'est encore disponible, choisis l'agent le plus pertinent
  pour la question (souvent doc_agent pour une question technique, sql_agent
  pour une question sur les métadonnées du corpus, web_agent pour une question
  externe/récente).
- Si la question nécessite de COMBINER plusieurs sources (ex: une question
  technique ET une question sur les statistiques du corpus), appelle les
  agents nécessaires les uns après les autres.
- Si un résultat déjà obtenu semble insuffisant ou hors sujet, tu peux
  reformuler la question et rappeler un agent (reformulation).
- Si l'itération actuelle atteint la limite, choisis 'finish' même si
  l'information est incomplète.
- Ne rappelle pas un agent qui a déjà donné un résultat clairement suffisant.
- Dès que tu as assez d'éléments pour répondre, choisis 'finish'.
"""


def supervisor_node(state: AgentState) -> dict:
    iteration = state.get("iteration", 0) + 1
    max_iterations = state.get("max_iterations", 4)

    if iteration > max_iterations:
        return {
            "next_agent": "finish",
            "route_reason": "Limite d'itérations atteinte.",
            "iteration": iteration,
        }

    prompt = _SUPERVISOR_PROMPT.format(
        question=state.get("original_question", state.get("question", "")),
        doc_result=state.get("doc_result") or "(aucun)",
        sql_result=state.get("sql_result") or "(aucun)",
        web_result=state.get("web_result") or "(aucun)",
        iteration=iteration,
        max_iterations=max_iterations,
    )

    decision = _router_llm.invoke([SystemMessage(content=prompt)])

    # Pour l'expérience "sources identiques" de l'Étape 8 (comparaison à
    # périmètre égal avec le RAG classique) : on peut restreindre les
    # agents autorisés. Si le LLM choisit un agent non autorisé, on force
    # 'finish' pour garantir l'équité expérimentale, quoi que décide le LLM.
    allowed_agents = state.get("allowed_agents")
    next_agent = decision.next_agent
    if allowed_agents is not None and next_agent not in allowed_agents and next_agent != "finish":
        next_agent = "finish"

    trace_entry = {
        "agent": "orchestrator",
        "action": "route",
        "decision": next_agent,
        "reason": decision.reason,
    }

    return {
        "next_agent": next_agent,
        "question": decision.reformulated_question,
        "route_reason": decision.reason,
        "iteration": iteration,
        "trace": state.get("trace", []) + [trace_entry],
    }


def route_from_supervisor(state: AgentState) -> str:
    """Fonction de routage conditionnel utilisée par LangGraph (graph.py)."""
    return state.get("next_agent", "finish")

_SYNTHESIS_SYSTEM_PROMPT = """Tu es l'agent de synthèse final d'un système RAG agentique.

Tu reçois les résultats de plusieurs agents spécialisés (documents, SQL, web).

RÈGLE DE DÉCISION (à appliquer EN PREMIER, avant de rédiger quoi que ce soit) :
- Regarde les résultats fournis ci-dessous.
- CAS A — Si AU MOINS UN résultat contient une information utile et liée à
  la question : rédige UNIQUEMENT la réponse basée sur ce contenu. Il est
  INTERDIT d'écrire la phrase "Je ne trouve pas suffisamment d'informations"
  dans ce cas, même partiellement, même en complément de la réponse.
- CAS B — Si AUCUN résultat ne contient d'information utile : réponds
  EXACTEMENT et UNIQUEMENT (rien d'autre, aucun contenu après) :
  "Je ne trouve pas suffisamment d'informations dans les sources disponibles
  pour répondre à cette question."
- Ces deux cas sont MUTUELLEMENT EXCLUSIFS. Ne jamais combiner les deux dans
  la même réponse.

Si tu es dans le CAS A :
1. Rédige une réponse claire et directe, en combinant UNIQUEMENT les
   informations fournies ci-dessous (jamais tes connaissances générales).
2. À la toute fin de ta réponse, ajoute une ligne "Sources : " suivie des
   identifiants RÉELS trouvés dans les résultats ci-dessus (jamais le mot
   littéral "chunk_id" ou "url" : remplace-le toujours par la vraie valeur
   lue dans les résultats). Exemple concret de ce qui est attendu si les
   résultats contiennent le chunk MARKDOWN_FASTAPI_TUTORIAL_BODY_MD_CHUNK_4 :
   "Sources : MARKDOWN_FASTAPI_TUTORIAL_BODY_MD_CHUNK_4". Pour une donnée
   venant de la base SQL, écris simplement "(base SQL)".
3. Ne cite pas un agent qui n'a rien apporté d'utile à la réponse.
"""


def synthesize_node(state: AgentState) -> dict:
    question = state.get("original_question", state.get("question", ""))

    parts = []
    if state.get("doc_result"):
        parts.append(f"=== Résultat agent Documents ===\n{state['doc_result']}")
    if state.get("sql_result"):
        parts.append(f"=== Résultat agent SQL ===\n{state['sql_result']}")
    if state.get("web_result"):
        parts.append(f"=== Résultat agent Web ===\n{state['web_result']}")

    collected = "\n\n".join(parts) if parts else "(aucun résultat obtenu par les agents)"

    user_prompt = f"Question : {question}\n\n{collected}"

    is_revision = bool(state.get("needs_revision") and state.get("revision_feedback"))
    if is_revision:
        user_prompt += (
            f"\n\n--- CORRECTION DEMANDÉE ---\n"
            f"Ta précédente tentative de réponse était :\n{state.get('final_answer', '')}\n\n"
            f"Un agent de relecture a signalé ce problème à corriger :\n"
            f"{state['revision_feedback']}\n"
            f"Rédige une nouvelle réponse qui corrige ce problème précis."
        )

    response = _llm.invoke(
        [SystemMessage(content=_SYNTHESIS_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
    )

    final_answer = response.content.strip()

    trace_entry = {
        "agent": "orchestrator",
        "action": "revise" if is_revision else "synthesize",
        "output_preview": final_answer[:300],
    }

    return {
        "final_answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
        "trace": state.get("trace", []) + [trace_entry],
        "revision_count": state.get("revision_count", 0) + (1 if is_revision else 0),
        "needs_revision": False,
    }
