"""
Script de diagnostic : isole chaque brique pour voir où ça ralentit/bloque.
Lance-le avec : python debug_agentic.py
"""

import time


def timed(label, fn):
    print(f"--> {label} ...", flush=True)
    t0 = time.time()
    result = fn()
    print(f"<-- {label} terminé en {time.time() - t0:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    # 1) Un simple appel LLM brut (sans outil, sans structured output)
    from langchain_ollama import ChatOllama
    from src.agentic.config import OLLAMA_MODEL, OLLAMA_BASE_URL

    llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    timed("LLM simple invoke", lambda: llm.invoke("Dis bonjour en un mot").content)

    # 2) Le routeur structuré SEUL (sans le reste du graphe)
    from src.agentic.agents.orchestrator import _router_llm, _SUPERVISOR_PROMPT
    from langchain_core.messages import SystemMessage

    prompt = _SUPERVISOR_PROMPT.format(
        question="How can I declare a path parameter in FastAPI?",
        doc_result="(aucun)", sql_result="(aucun)", web_result="(aucun)",
        iteration=1, max_iterations=4,
    )
    decision = timed(
        "Routeur structuré (with_structured_output)",
        lambda: _router_llm.invoke([SystemMessage(content=prompt)]),
    )
    print("Décision :", decision)

    # 3) Un seul agent spécialisé (doc_agent), isolé
    from src.agentic.agents.doc_agent import doc_agent_node

    out = timed(
        "doc_agent_node seul",
        lambda: doc_agent_node({"question": "How can I declare a path parameter in FastAPI?"}),
    )
    print("doc_result (300 premiers car.) :", out["doc_result"][:300])
