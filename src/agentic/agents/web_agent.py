from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.agentic.state import AgentState
from src.agentic.tools.web_tool import get_last_web_sources, web_search

_SYSTEM_PROMPT = """Tu es l'agent "Web" d'un système RAG agentique.
Ton seul outil est web_search : utilise-le pour trouver des informations
externes, récentes ou absentes de la documentation interne. Appelle
l'outil au moins une fois. Résume fidèlement les résultats trouvés et
cite les URLs sources."""

_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.2)
_react_agent = create_react_agent(_llm, tools=[web_search])


def web_agent_node(state: AgentState) -> dict:
    question = state.get("question") or state.get("original_question", "")

    result = _react_agent.invoke(
        {"messages": [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=question)]}
    )
    answer_text = result["messages"][-1].content

    trace_entry = {
        "agent": "web_agent",
        "action": "web_search",
        "input": question,
        "output_preview": answer_text[:300],
    }

    sources = get_last_web_sources()

    return {
        "web_result": answer_text,
        "sources": state.get("sources", []) + sources,
        "trace": state.get("trace", []) + [trace_entry],
    }
