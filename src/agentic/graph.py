from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

from src.agentic.agents.doc_agent import doc_agent_node
from src.agentic.agents.orchestrator import route_from_supervisor, supervisor_node, synthesize_node
from src.agentic.agents.reviewer_agent import reviewer_node, route_from_reviewer
from src.agentic.agents.sql_agent import sql_agent_node
from src.agentic.agents.web_agent import web_agent_node
from src.agentic.guardrails import input_guardrail, safe_node
from src.agentic.state import AgentState
from src.agentic.telemetry import TokenUsageCallback


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("orchestrator", safe_node(supervisor_node, "orchestrator"))
    graph.add_node("doc_agent", safe_node(doc_agent_node, "doc_agent"))
    graph.add_node("sql_agent", safe_node(sql_agent_node, "sql_agent"))
    graph.add_node("web_agent", safe_node(web_agent_node, "web_agent"))
    graph.add_node("synthesize", safe_node(synthesize_node, "synthesize"))
    graph.add_node("reviewer", safe_node(reviewer_node, "reviewer"))

    graph.set_entry_point("orchestrator")

    # Routage dynamique depuis l'orchestrateur vers l'agent choisi, ou la synthèse
    graph.add_conditional_edges(
        "orchestrator",
        route_from_supervisor,
        {
            "doc_agent": "doc_agent",
            "sql_agent": "sql_agent",
            "web_agent": "web_agent",
            "finish": "synthesize",
        },
    )

    # Chaque agent spécialisé revient vers l'orchestrateur (boucle de décision)
    graph.add_edge("doc_agent", "orchestrator")
    graph.add_edge("sql_agent", "orchestrator")
    graph.add_edge("web_agent", "orchestrator")

    graph.add_edge("synthesize", "reviewer")

    # Si le reviewer approuve (ou si la limite de révisions est atteinte) -> fin.
    # Sinon -> retour à "synthesize" avec le feedback de correction (Reflection).
    graph.add_conditional_edges(
        "reviewer",
        route_from_reviewer,
        {
            "revise": "synthesize",
            "end": END,
        },
    )

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_agentic_rag(
    question: str,
    max_iterations: int = 3,
    allowed_agents: list[str] | None = None,
) -> dict[str, Any]:
    """
    Point d'entrée principal du RAG agentique (utilisé par l'UI et
    l'évaluation comparative).

    Args:
        allowed_agents: si fourni (ex: ["doc_agent"]), restreint les agents
            que l'orchestrateur peut appeler. Utilisé pour l'expérience
            "sources identiques (documents uniquement)" de l'Étape 8, afin
            de comparer équitablement avec le RAG classique.

    Returns un dict avec : question, answer, sources, trace, error (si refus
    par le garde-fou d'entrée), ainsi que des métriques pour l'évaluation
    (duration_s, llm_calls, prompt_tokens, completion_tokens, total_tokens).
    """
    refusal = input_guardrail(question)
    if refusal:
        return {
            "question": question,
            "answer": refusal,
            "sources": [],
            "trace": [{"agent": "guardrail", "action": "refuse", "reason": refusal}],
            "duration_s": 0.0,
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    graph = get_graph()

    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "original_question": question,
        "iteration": 0,
        "max_iterations": max_iterations,
        "allowed_agents": allowed_agents,
        "sources": [],
        "trace": [],
    }

    usage_callback = TokenUsageCallback()

    t0 = time.perf_counter()
    final_state = graph.invoke(
        initial_state,
        config={"recursion_limit": 50, "callbacks": [usage_callback]},
    )
    duration_s = time.perf_counter() - t0

    usage = usage_callback.as_dict()

    # Contexte brut (pour le juge LLM de l'Étape 8 : vérifier la cohérence
    # de la réponse finale avec ce que les agents ont réellement trouvé).
    context_parts = []
    if final_state.get("doc_result"):
        context_parts.append(f"[Documents]\n{final_state['doc_result']}")
    if final_state.get("sql_result"):
        context_parts.append(f"[SQL]\n{final_state['sql_result']}")
    if final_state.get("web_result"):
        context_parts.append(f"[Web]\n{final_state['web_result']}")

    return {
        "question": question,
        "answer": final_state.get("final_answer", "(pas de réponse générée)"),
        "sources": final_state.get("sources", []),
        "context_text": "\n\n".join(context_parts),
        "trace": final_state.get("trace", []),
        "revision_count": final_state.get("revision_count", 0),
        "error": final_state.get("error"),
        "duration_s": duration_s,
        **usage,
    }


if __name__ == "__main__":
    import json

    q = "How can I declare a path parameter in FastAPI, and how many documents come from the FastAPI source?"
    result = run_agentic_rag(q)
    print(json.dumps(result, ensure_ascii=False, indent=2))
