import sys
from pathlib import Path
import re
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import time
import streamlit as st
from src.rag.rag_pipeline import RAGPipeline



st.set_page_config(
    page_title="DocMind — Technical Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)



st.markdown("""
<style>
/* ── Variables globales ── */
:root {
    --primary:       #6366f1;
    --primary-light: #818cf8;
    --primary-dark:  #4f46e5;
    --accent:        #06b6d4;
    --success:       #10b981;
    --warning:       #f59e0b;
    --danger:        #ef4444;
    --bg-main:       #0f172a;
    --bg-card:       #1e293b;
    --bg-card2:      #263148;
    --border:        #334155;
    --text-primary:  #f1f5f9;
    --text-secondary:#94a3b8;
    --text-muted:    #64748b;
    --radius:        12px;
    --radius-sm:     8px;
    --shadow:        0 4px 24px rgba(0,0,0,0.3);
}

/* ── Reset & fond global ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ── Masquer éléments par défaut Streamlit ── */
#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stDecoration"] { display: none !important; }
/* Le bouton de repli/dépli de la sidebar fait partie du header masqué
   ci-dessus : on le remet explicitement visible pour pouvoir toujours
   rouvrir la sidebar si elle se replie. */
[data-testid="stSidebarCollapsedControl"] {
    visibility: visible !important;
    display: flex !important;
    z-index: 999999 !important;
}
/* Solution définitive : on empêche la sidebar de se replier du tout,
   quel que soit l'état interne de Streamlit (transform/width appliqués
   quand elle est "collapsed"). */
[data-testid="stSidebar"] {
    min-width: 320px !important;
    width: 320px !important;
    transform: none !important;
    visibility: visible !important;
    position: relative !important;
}
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 320px !important;
    width: 320px !important;
    margin-left: 0 !important;
    transform: none !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1a2540 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label {
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Selectbox, text_input, slider ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] > div > div > input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.25) !important;
}

/* ── Métriques ── */
[data-testid="metric-container"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 16px 20px !important;
    box-shadow: var(--shadow) !important;
    transition: transform 0.2s, border-color 0.2s !important;
}
[data-testid="metric-container"]:hover {
    border-color: var(--primary) !important;
    transform: translateY(-2px) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-size: 1.5rem !important;
    font-weight: 600 !important;
}

/* ── Bouton principal ── */
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 14px 28px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.03em !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.4) !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, var(--primary-light) 0%, var(--primary) 100%) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
    transform: translateY(-1px) !important;
}

/* ── Boutons exemples ── */
[data-testid="stButton"] > button {
    background: var(--bg-card) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-size: 0.82rem !important;
    padding: 8px 12px !important;
    transition: all 0.15s ease !important;
}
[data-testid="stButton"] > button:hover {
    background: var(--bg-card2) !important;
    border-color: var(--primary) !important;
    color: var(--primary-light) !important;
}

/* ── Zone de texte ── */
[data-testid="stTextArea"] div[data-baseweb="textarea"],
[data-testid="stTextArea"] div[data-baseweb="base-input"] {
    background-color: var(--bg-card) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stTextArea"] textarea {
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    caret-color: var(--text-primary) !important;
    font-size: 0.95rem !important;
    padding: 14px 16px !important;
}
[data-testid="stTextArea"] textarea::placeholder {
    color: var(--text-secondary) !important;
    -webkit-text-fill-color: var(--text-secondary) !important;
}
[data-testid="InputInstructions"] { color: var(--text-muted) !important; }

/* ── Liste déroulante (retriever) ── */
[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}

/* ── Blocs de code et code en ligne (réponses, chunks) ── */
[data-testid="stCode"], [data-testid="stCode"] pre,
[data-testid="stMarkdownContainer"] pre, [data-testid="stJson"] {
    background-color: var(--bg-card) !important;
    border-radius: var(--radius-sm) !important;
}
[data-testid="stCode"] code, [data-testid="stMarkdownContainer"] pre code {
    background: transparent !important;
    color: var(--text-primary) !important;
}
[data-testid="stMarkdownContainer"] :not(pre) > code {
    background-color: var(--bg-card2) !important;
    color: #a5b4fc !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    margin-bottom: 8px !important;
    overflow: hidden !important;
}
[data-testid="stExpander"]:hover {
    border-color: var(--primary) !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: var(--radius) !important;
    padding: 4px !important;
    gap: 4px !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: var(--primary) !important;
    color: white !important;
}

/* ── Toggle ── */
[data-testid="stToggle"] span {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Composants custom ── */
.hero-header {
    background: linear-gradient(135deg, #1e293b 0%, #263148 50%, #1a2540 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 8px 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: var(--text-secondary);
    margin: 0;
    line-height: 1.6;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3);
    color: var(--primary-light);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin-bottom: 16px;
}

.answer-card {
    background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-card2) 100%);
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: var(--radius);
    padding: 24px 28px;
    line-height: 1.75;
    color: var(--text-primary);
    font-size: 0.95rem;
    box-shadow: var(--shadow);
    margin-top: 8px;
}

.metric-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 20px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
}
.metric-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 4px;
}
.metric-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text-primary);
}
.metric-sub {
    font-size: 0.75rem;
    color: var(--text-muted);
}

.chunk-score {
    display: inline-block;
    background: rgba(99,102,241,0.15);
    color: var(--primary-light);
    border: 1px solid rgba(99,102,241,0.25);
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 8px;
}
.chunk-score-warn {
    background: rgba(245,158,11,0.15);
    color: #fbbf24;
    border-color: rgba(245,158,11,0.25);
}

.section-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    font-weight: 600;
    margin-bottom: 10px;
}

.perf-bar-bg {
    background: var(--border);
    border-radius: 4px;
    height: 5px;
    margin-top: 4px;
    overflow: hidden;
}
.perf-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, var(--primary), var(--accent));
}

.info-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(6,182,212,0.1);
    border: 1px solid rgba(6,182,212,0.2);
    color: var(--accent);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
}

.footer-bar {
    text-align: center;
    padding: 16px;
    color: var(--text-muted);
    font-size: 0.78rem;
    border-top: 1px solid var(--border);
    margin-top: 32px;
    letter-spacing: 0.03em;
}

</style>
""", unsafe_allow_html=True)




CHUNKS_PATH = Path("data/processed/chunks.json")


@st.cache_resource(show_spinner="⚙️ Initialisation du moteur sémantique…")
def load_semantic():
    from src.retrieval.semantic_retriever import SemanticRetriever
    return SemanticRetriever(chunks_path=CHUNKS_PATH)


@st.cache_resource(show_spinner="⚙️ Initialisation de BM25…")
def load_bm25():
    from src.retrieval.bm25_retriever import BM25Retriever
    return BM25Retriever(chunks_path=CHUNKS_PATH)


@st.cache_resource(show_spinner="⚙️ Initialisation du moteur hybride…")
def load_hybrid():
    from src.retrieval.hybrid_retriever import HybridRetriever
    return HybridRetriever()


@st.cache_resource(show_spinner="⚙️ Initialisation du moteur hybride pondéré…")
def load_weighted_hybrid():
    from src.retrieval.hybrid_retriever import HybridRetriever
    return HybridRetriever(alpha=0.7, mode="weighted_rrf")




PERF_DATA = {
    "Semantic (FAISS)"           : {"MRR": 0.711, "P@3": 0.556, "nDCG@3": 0.497},
    "BM25"                       : {"MRR": 0.411, "P@3": 0.333, "nDCG@3": 0.274},
    "Hybrid (BM25 + Semantic)"   : {"MRR": 0.628, "P@3": 0.500, "nDCG@3": 0.412},
    "Hybrid Pondéré (alpha=0.7)" : {"MRR": 0.628, "P@3": 0.500, "nDCG@3": 0.412},
}

with st.sidebar:
    st.markdown('<div style="padding: 8px 0 20px 0;">', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:1.3rem;font-weight:700;color:#f1f5f9;letter-spacing:-0.02em;">'
        '🧠 DocMind</div>'
        '<div style="font-size:0.75rem;color:#64748b;margin-top:2px;">RAG </div>',
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">⚙️ Mode</div>', unsafe_allow_html=True)
    app_mode = st.radio(
        "Mode",
        options=["RAG classique", "Agentic RAG (multi-sources)"],
        index=0,
        label_visibility="collapsed",
    )
    st.markdown("---")

    st.markdown('<div class="section-label">🔍 Retriever</div>', unsafe_allow_html=True)
    retriever_choice = st.selectbox(
        "Algorithme",
        options=list(PERF_DATA.keys()),
        index=0,
        label_visibility="collapsed",
    )

    top_k = st.slider("top_k — chunks récupérés", 1, 10, 5)

    st.markdown("---")
    st.markdown('<div class="section-label">🤖 Modèle LLM</div>', unsafe_allow_html=True)
    ollama_url = st.text_input("URL Ollama", value="http://localhost:11434/api/chat",
                               label_visibility="collapsed")
    model_name = st.text_input("Modèle Ollama", value="qwen3:1.7b",
                               label_visibility="collapsed")
    temperature = st.slider("Température", 0.0, 1.0, 0.1, 0.05)

    st.markdown("---")
    st.markdown('<div class="section-label">🎛️ Affichage</div>', unsafe_allow_html=True)
    show_chunks = st.toggle("Chunks récupérés", value=True)
    show_scores = st.toggle("Scores de similarité", value=True)

    st.markdown("---")
    st.markdown('<div class="section-label">📊 Performance évaluée</div>', unsafe_allow_html=True)
    p = PERF_DATA[retriever_choice]
    for metric, val in p.items():
        pct = int(val * 100)
        st.markdown(
            f'<div style="margin-bottom:12px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="font-size:0.8rem;color:#94a3b8;">{metric}</span>'
            f'<span style="font-size:0.85rem;font-weight:600;color:#f1f5f9;">{val:.3f}</span>'
            f'</div>'
            f'<div class="perf-bar-bg"><div class="perf-bar-fill" style="width:{pct}%"></div></div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.72rem;color:#475569;text-align:center;line-height:1.5;">'
        'sentence-transformers · FAISS · BM25<br>Ollama · Streamlit</div>',
        unsafe_allow_html=True
    )




st.markdown("""
<div class="hero-header">
  <div class="hero-badge">🧠 RAG · Retrieval-Augmented Generation</div>
  <div class="hero-title">Technical Doc Assistant</div>
  <div class="hero-subtitle">
    Posez une question sur <strong>FastAPI</strong>, les <strong>exceptions Python</strong> ou l'<strong>OpenAPI</strong> —
    le système récupère les passages les plus pertinents et génère une réponse
    ancrée exclusivement dans la documentation.
  </div>
</div>
""", unsafe_allow_html=True)




EXAMPLE_QUERIES = [
    ("🛣️", "How can I declare a path parameter in FastAPI?"),
    ("❌", "How do I handle HTTP 404 errors in FastAPI?"),
    ("✅", "How can I validate a request body with Pydantic?"),
    ("🔀", "What is the difference between path and query parameters?"),
    ("🐍", "What happens when a Python KeyError is raised?"),
    ("📋", "How can I create a POST endpoint that accepts user information?"),
]

with st.expander("💡 Exemples de questions — cliquez pour lancer", expanded=False):
    cols = st.columns(2)
    for i, (icon, q) in enumerate(EXAMPLE_QUERIES):
        if cols[i % 2].button(f"{icon} {q}", key=f"ex_{i}", use_container_width=True):
            st.session_state["prefill_question"] = q

st.markdown('<div style="height: 4px;"></div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# Zone de saisie
# ─────────────────────────────────────────────────────────

prefill = st.session_state.pop("prefill_question", "")

with st.form("question_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        question = st.text_area(
            "Question",
            value=prefill,
            height=72,
            placeholder="Ex: How do I validate query parameters in FastAPI?",
            label_visibility="collapsed",
        )
    with col_btn:
        st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "🔍 Lancer",
            use_container_width=True,
            type="primary",
        )




if submitted and question.strip() and app_mode == "Agentic RAG (multi-sources)":
    question = question.strip()

    from src.agentic.graph import run_agentic_rag

    t0 = time.perf_counter()
    with st.spinner("🤖 Orchestration multi-agents en cours (Documents / SQL / Web)… peut prendre plusieurs minutes en local"):
        result = run_agentic_rag(question)
    total_s = time.perf_counter() - t0

    st.markdown("---")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("⏱️ Temps total", f"{total_s:.1f} s")
    mc2.metric("📚 Sources utilisées", f"{len(result['sources'])}")
    mc3.metric("🔁 Étapes agent", f"{len(result['trace'])}")
    mc4.metric("🔎 Révisions", f"{result.get('revision_count', 0)}")

    st.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)

    tab_answer, tab_sources, tab_trace = st.tabs(
        ["💬 Réponse", "📂 Sources", "🛠️ Trace des agents"]
    )

    with tab_answer:
        answer = result["answer"]
        is_abstention = "Je ne trouve pas" in answer or "insufficient" in answer.lower()
        if result.get("error"):
            st.error(f"⚠️ Une erreur est survenue pendant l'orchestration : {result['error']}")
        if is_abstention:
            st.markdown(
                '<div style="background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);'
                'border-left:4px solid #f59e0b;border-radius:12px;padding:16px 20px;'
                'color:#fbbf24;font-size:0.9rem;">⚠️ '
                + answer + '</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(answer)

        st.markdown(
            '<div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;">'
            '<span class="info-pill">🧩 Architecture Multi-Agent</span>'
            f'<span class="info-pill">📄 {len(result["sources"])} sources</span>'
            '</div>',
            unsafe_allow_html=True
        )

    with tab_sources:
        if result["sources"]:
            for i, src in enumerate(result["sources"], 1):
                tool = src.get("tool", "?")
                if tool == "document_search":
                    label = f"📝 {src.get('document_title', '?')} — {src.get('chunk_id', '?')}"
                    detail = f"Score: {src.get('score', 0):.4f} · Fichier: {src.get('filename', '?')}"
                else:
                    label = f"🌐 {src.get('title', '?')}"
                    detail = src.get("url", "")
                with st.expander(f"{i}. {label}", expanded=False):
                    st.markdown(detail)
        else:
            st.info("Aucune source documentaire/web n'a été utilisée pour cette réponse (ex: réponse basée uniquement sur la base SQL, ou abstention).")

    with tab_trace:
        st.markdown("#### Journal des actions de l'orchestrateur (traçabilité)")
        for i, step in enumerate(result["trace"], 1):
            agent = step.get("agent", "?")
            action = step.get("action", "?")
            icon = {
                "orchestrator": "🧭", "doc_agent": "📝", "sql_agent": "🗄️",
                "web_agent": "🌐", "reviewer": "🔎", "guardrail": "🛡️",
            }.get(agent, "⚙️")
            with st.expander(f"{i}. {icon} {agent} → {action}", expanded=False):
                st.json(step)

elif submitted and question.strip() and app_mode == "RAG classique":
    question = question.strip()

    with st.spinner("Chargement du retriever…"):
        if retriever_choice == "Semantic (FAISS)":
            retriever = load_semantic()
        elif retriever_choice == "BM25":
            retriever = load_bm25()
        elif retriever_choice == "Hybrid Pondéré (alpha=0.7)":
            retriever = load_weighted_hybrid()
        else:
            retriever = load_hybrid()

        pipeline = RAGPipeline(
        retriever=retriever,
        model=model_name,
        ollama_url=ollama_url,
        top_k=top_k,
        temperature=temperature,
    )

    t0 = time.perf_counter()
    with st.spinner("🔍 Retrieval en cours…"):
        results = pipeline.retrieve(question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    context, messages = pipeline.build_messages(question, results)

    t1 = time.perf_counter()
    with st.spinner(f"🤖 Génération avec {model_name}…"):
        try:
            answer = pipeline.generate(messages)
        except requests.exceptions.ConnectionError:
            answer = f"❌ Connexion à Ollama impossible. Vérifiez `ollama serve` et le modèle `{model_name}`."
        except requests.exceptions.Timeout:
            answer = "❌ Timeout — le modèle a mis trop de temps. Réessayez ou réduisez top_k."
        except Exception as e:
            answer = f"❌ Erreur inattendue : {e}"
    llm_s = time.perf_counter() - t1

    st.markdown("---")

    # ── Métriques
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("⚡ Retrieval",    f"{retrieval_ms:.0f} ms")
    mc2.metric("🤖 Génération",   f"{llm_s:.1f} s")
    mc3.metric("📄 Chunks",       f"{len(results)} / {top_k}")
    mc4.metric("🔧 Retriever",    retriever_choice.split(" ")[0])

    st.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)

    # ── Onglets résultats
    tab_answer, tab_chunks, tab_debug = st.tabs(
        ["💬 Réponse", "📂 Chunks récupérés", "🛠️ Debug / Contexte"]
    )

    with tab_answer:
        # Détecter abstention
        is_abstention = "Je ne trouve pas" in answer or "insufficient" in answer.lower()
        if is_abstention:
            st.markdown(
                '<div style="background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);'
                'border-left:4px solid #f59e0b;border-radius:12px;padding:16px 20px;'
                'color:#fbbf24;font-size:0.9rem;">⚠️ '
                + answer + '</div>',
                unsafe_allow_html=True
            )
        else:
      
            st.markdown(answer)
  

        # Pills d'info
        st.markdown(
            f'<div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;">'
            f'<span class="info-pill">🔧 {retriever_choice}</span>'
            f'<span class="info-pill">📄 {len(results)} chunks</span>'
            f'<span class="info-pill">🌡️ temp={temperature}</span>'
            f'<span class="info-pill">k={top_k}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    with tab_chunks:
        if results:
            for i, r in enumerate(results, 1):
                score   = r.get("score", 0)
                fmt     = r.get("format", "?")
                title   = r.get("document_title", "?")
                cid     = r.get("chunk_id", "?")
                content = r.get("content", "").strip()
                icon    = {"markdown": "📝", "html": "🌐", "openapi": "⚙️"}.get(fmt, "📄")

                # Couleur du score
                if score >= 0.55:
                    score_cls = "chunk-score"
                else:
                    score_cls = "chunk-score chunk-score-warn"

                score_badge = (
                    f'<span class="{score_cls}">{score:.4f}</span>'
                    if show_scores else ""
                )
                label = f"{icon} Chunk {i} — {title}"
                score_txt = f" · {score:.4f}" if show_scores else ""

                with st.expander(f"{label}{score_txt}", expanded=False):
                    ci1, ci2, ci3 = st.columns(3)
                    ci1.markdown(f"**ID**\n\n`{cid}`")
                    ci2.markdown(f"**Format**\n\n{fmt}")
                    ci3.markdown(f"**Source**\n\n{r.get('source','?')}")
                    st.code(content[:1000] + ("…" if len(content) > 1000 else ""), language="text")
        else:
            st.warning("⚠️ Aucun chunk récupéré. Vérifiez `data/processed/chunks.json`.")

    with tab_debug:
        st.markdown("#### Contexte envoyé au LLM")
        st.text_area("Contexte brut", value=context, height=400, label_visibility="collapsed")
        st.markdown("#### Prompt complet")
        for m in messages:
            with st.expander(f"[{m['role'].upper()}]", expanded=False):
                st.text(m["content"])

if submitted and not question.strip():
    st.warning("⚠️ Veuillez entrer une question avant de lancer la recherche.")




st.markdown(
    '<div class="footer-bar">'
    '🧠 <strong>DocMind</strong> — Technical Doc Assistant · '
    'Created by · Zahra Charana  '
    '</div>',
    unsafe_allow_html=True
)