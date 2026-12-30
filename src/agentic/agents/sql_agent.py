from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.agentic.state import AgentState
from src.agentic.tools.sql_tool import sql_search

_SYSTEM_PROMPT = """Tu es l'agent "SQL" d'un système RAG agentique.
Ton seul outil est sql_search : utilise-le pour répondre aux questions
portant sur les métadonnées structurées du corpus (sources, documents,
formats, scores de pertinence, licences). Appelle l'outil au moins une
fois. Explique le résultat en langage naturel, en gardant les chiffres
exacts retournés par la requête SQL. N'invente aucune donnée."""

_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
_react_agent = create_react_agent(_llm, tools=[sql_search])


def sql_agent_node(state: AgentState) -> dict:
    question = state.get("question") or state.get("original_question", "")

    result = _react_agent.invoke(
        {"messages": [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=question)]}
    )
    answer_text = result["messages"][-1].content

    # Retrouve la requête SQL effectivement exécutée pour la traçabilité,
    # en relisant les messages d'outil (ToolMessage) de la conversation.
    executed_sql = None
    for msg in result["messages"]:
        if getattr(msg, "name", None) == "sql_search":
            executed_sql = msg.content
            break

    trace_entry = {
        "agent": "sql_agent",
        "action": "sql_search",
        "input": question,
        "output_preview": (executed_sql or answer_text)[:300],
    }

    return {
        "sql_result": answer_text,
        "trace": state.get("trace", []) + [trace_entry],
    }
