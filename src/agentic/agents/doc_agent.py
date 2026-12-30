from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from src.agentic.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.agentic.state import AgentState
from src.agentic.tools.doc_tool import document_search, get_last_doc_sources

_SYSTEM_PROMPT = """Tu es l'agent "Documents" d'un système RAG agentique.
Ton seul outil est document_search : utilise-le pour trouver les passages
de documentation interne (FastAPI, Python, OpenAPI) pertinents pour la
question. Appelle l'outil au moins une fois. Une fois les résultats
obtenus, résume fidèlement ce qu'ils contiennent sans ajouter de
connaissance extérieure. Cite les chunk_id trouvés."""

_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1)
_react_agent = create_react_agent(_llm, tools=[document_search])


def doc_agent_node(state: AgentState) -> dict:
    question = state.get("question") or state.get("original_question", "")

    result = _react_agent.invoke(
        {"messages": [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=question)]}
    )
    answer_text = result["messages"][-1].content

    trace_entry = {
        "agent": "doc_agent",
        "action": "document_search",
        "input": question,
        "output_preview": answer_text[:300],
    }

    sources = get_last_doc_sources()

    return {
        "doc_result": answer_text,
        "sources": state.get("sources", []) + sources,
        "trace": state.get("trace", []) + [trace_entry],
    }
