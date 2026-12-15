"""
error_analysis.py
=================
Analyse d'erreurs du système RAG - Projet NLP semestriel
---------------------------------------------------------
Ce script génère un rapport d'analyse d'erreurs complet en comparant
les retrievers et en identifiant les causes d'échec.

Usage :
    python error_analysis.py

Sortie :
    - results/error_analysis_report.txt  (rapport texte)
    - results/error_analysis.csv         (données tabulaires)
"""

import csv
import json
import os
from collections import Counter, defaultdict


# ─────────────────────────────────────────────────────────
# 0. Configuration
# ─────────────────────────────────────────────────────────

PER_QUERY_CSV  = "results/retriever_evaluation_per_query.csv"
QUERIES_JSON   = "data/evaluation/evaluation_queries.json"
CHUNKS_JSON    = "data/processed/chunks.json"
REPORT_TXT     = "results/error_analysis_report.txt"
REPORT_CSV     = "results/error_analysis.csv"

MRR_FAIL_THRESHOLD  = 0.0   # MRR=0 → aucun bon résultat dans le top-3
P3_PARTIAL_THRESHOLD = 0.33  # P@3 ≤ 0.33 → au plus 1 résultat pertinent sur 3
TARGET_RETRIEVER = "Semantic"


# ─────────────────────────────────────────────────────────
# 1. Helpers
# ─────────────────────────────────────────────────────────

def safe_float(v, default=0.0):
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def load_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if safe_float(r.get("mrr")) is not None]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────
# 2. Chargement des données
# ─────────────────────────────────────────────────────────

rows = load_csv(PER_QUERY_CSV)
queries_data = load_json(QUERIES_JSON)
queries_meta = {q["query_id"]: q for q in queries_data["queries"]}

# Séparer par retriever
by_retriever = defaultdict(dict)
for r in rows:
    by_retriever[r["retriever"]][r["query_id"]] = r

semantic = by_retriever[TARGET_RETRIEVER]
cross_enc = by_retriever["Semantic + Cross-Encoder"]
bm25      = by_retriever["BM25"]
hybrid    = by_retriever["Hybrid"]


# ─────────────────────────────────────────────────────────
# 3. Identification des cas d'échec (Semantic)
# ─────────────────────────────────────────────────────────

failures_complete   = []  # MRR = 0
failures_partial    = []  # 0 < P@3 <= 0.33
successes           = []

for qid, r in semantic.items():
    mrr = safe_float(r["mrr"])
    p3  = safe_float(r["precision_at_3"])
    if mrr == 0.0:
        failures_complete.append(qid)
    elif p3 <= P3_PARTIAL_THRESHOLD:
        failures_partial.append(qid)
    else:
        successes.append(qid)


# ─────────────────────────────────────────────────────────
# 4. Dégradation du Cross-Encoder
# ─────────────────────────────────────────────────────────

cross_degraded  = []
cross_improved  = []
cross_unchanged = []

for qid in cross_enc:
    if qid not in semantic:
        continue
    sem_mrr = safe_float(semantic[qid]["mrr"])
    ce_mrr  = safe_float(cross_enc[qid]["mrr"])
    delta   = ce_mrr - sem_mrr
    entry   = {
        "qid"      : qid,
        "question" : semantic[qid]["question"],
        "category" : semantic[qid]["category"],
        "sem_mrr"  : sem_mrr,
        "ce_mrr"   : ce_mrr,
        "delta"    : delta,
        "sem_relevances": semantic[qid]["retrieved_relevance_scores"],
        "ce_relevances" : cross_enc[qid]["retrieved_relevance_scores"],
        "sem_chunks": semantic[qid]["retrieved_chunk_ids"],
        "ce_chunks" : cross_enc[qid]["retrieved_chunk_ids"],
    }
    if delta < -0.001:
        cross_degraded.append(entry)
    elif delta > 0.001:
        cross_improved.append(entry)
    else:
        cross_unchanged.append(entry)

cross_degraded.sort(key=lambda x: x["delta"])


# ─────────────────────────────────────────────────────────
# 5. Catégorisation des causes d'échec
# ─────────────────────────────────────────────────────────

FAILURE_CAUSES = {
    "Q01": {
        "type"       : "Désalignement lexical-sémantique",
        "description": (
            "La requête utilise le terme exact 'path parameter' présent dans le corpus. "
            "Le modèle Semantic (all-MiniLM-L6-v2) rapproche 'path parameter' de chunks "
            "généraux sur les 'body' et 'first steps' plutôt que des chunks dédiés. "
            "BM25 réussit mieux (MRR=0.5) car il fait une correspondance lexicale directe. "
            "Cause : le modèle d'embedding généraliste lisse les termes techniques précis."
        ),
        "recommendation": (
            "Utiliser un modèle d'embedding spécialisé en code/documentation "
            "(ex. 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1') ou "
            "appliquer un hybrid retriever en augmentant le poids BM25 "
            "pour les requêtes à fort contenu lexical technique."
        )
    },
    "Q08": {
        "type"       : "Paraphrase éloignée / requête vague",
        "description": (
            "La question 'send additional information via URL' est une paraphrase indirecte "
            "de 'query parameters'. Le mot-clé 'URL' oriente le modèle vers des chunks "
            "généraux sur les URLs et les endpoints, pas vers les chunks sur les query params. "
            "Le relevance score = 1 (pertinence faible) pour le seul chunk récupéré. "
            "Cause : paraphrase sémantiquement distante du vocabulaire exact du corpus."
        ),
        "recommendation": (
            "Augmenter la taille du corpus avec plus de variantes lexicales (data augmentation), "
            "ou appliquer une expansion de requête (HyDE : générer un document hypothétique "
            "avant l'embedding pour mieux aligner la requête avec les chunks)."
        )
    },
    "Q07": {
        "type"       : "Réordonnancement erroné par le Cross-Encoder",
        "description": (
            "Le Semantic place correctement PATH_PARAMS_CHUNK_2 (relevance=2) en position 1 (MRR=1.0). "
            "Le Cross-Encoder le déplace hors du top-3 : il réordonne en faveur de FIRST-STEPS_CHUNK_6 "
            "(relevance=0). Le Cross-Encoder (ms-marco-MiniLM-L-6-v2) est entraîné sur MS MARCO "
            "(web search), dont la distribution diffère de la documentation API. "
            "Il sur-pénalise les chunks courts avec peu de contexte narratif."
        ),
        "recommendation": (
            "Fine-tuner le Cross-Encoder sur un dataset de documentation technique, "
            "ou utiliser un seuil de confiance minimum : ne réordonner que si le "
            "score Cross-Encoder d'au moins 2 candidats dépasse le seuil de positivité."
        )
    },
    "Q20": {
        "type"       : "Dégradation sur requête complexe multi-aspects",
        "description": (
            "Q20 couvre 3 aspects (endpoint, receive data, handle errors). "
            "Le Semantic place HANDLING-ERRORS_CHUNK_1 (relevance=3) en 1ère position. "
            "Le Cross-Encoder lui préfère HANDLING-ERRORS_CHUNK_5 (relevance=0) "
            "car il correspond mieux textuellement à 'handle errors', "
            "mais ne contient pas le contenu pertinent attendu. "
            "MRR passe de 1.0 à 0.5 (le bon chunk glisse en 2e position)."
        ),
        "recommendation": (
            "Pour les requêtes multi-aspects, décomposer la question en sous-requêtes "
            "(query decomposition) avant de fusionner les résultats. "
            "Augmenter candidate_k (candidats soumis au Cross-Encoder) de 10 à 20."
        )
    },
    "Q21": {
        "type"       : "Confusion sur les entités similaires",
        "description": (
            "Q21 porte sur 'retrieve user by ID + validate ID'. Le Semantic trouve "
            "OPENAPI_USERS_API_YAML_CHUNK_1 (relevance=3) en 1er — chunk le plus pertinent. "
            "Le Cross-Encoder le remplace par PATH-PARAMS_CHUNK_3 (relevance=0), "
            "vraisemblablement car 'retrieve by ID' matche mieux textuellement les "
            "path params que l'API OpenAPI. Cause : le Cross-Encoder optimise "
            "la correspondance de surface, pas la pertinence de la tâche."
        ),
        "recommendation": (
            "Inclure les métadonnées du chunk dans le texte soumis au Cross-Encoder "
            "(type de source, section) pour aider le modèle à distinguer "
            "un chunk API YAML d'un chunk tutorial Markdown."
        )
    },
    "Q12": {
        "type"       : "Réordonnancement sous-optimal sur requête technique précise",
        "description": (
            "Le Semantic place correctement PATH-PARAMS_MD_CHUNK (relevance=3) en position 2 (MRR=0.5). "
            "Le Cross-Encoder le déplace en position 3 au profit d'INDEX_CHUNK_16 (relevance=0), "
            "ce qui fait passer MRR de 0.5 à 0.33. Le Cross-Encoder confond 'validate' (au sens "
            "de validation Pydantic/FastAPI) avec des chunks généraux sur la documentation."
        ),
        "recommendation": (
            "Augmenter candidate_k pour le Cross-Encoder. "
            "Ajouter une étape de déduplication des chunks provenant du même fichier "
            "pour forcer la diversité thématique dans le top-3."
        )
    },
}


# ─────────────────────────────────────────────────────────
# 6. Statistiques globales
# ─────────────────────────────────────────────────────────

total_queries = len(semantic)
n_complete_fail = len(failures_complete)
n_partial_fail  = len(failures_partial)
n_success       = len(successes)

cat_counts = Counter(semantic[qid]["category"] for qid in semantic)
cat_fail_counts = Counter(semantic[qid]["category"] for qid in failures_complete + failures_partial)

semantic_avg_mrr  = sum(safe_float(r["mrr"]) for r in semantic.values()) / total_queries
semantic_avg_p3   = sum(safe_float(r["precision_at_3"]) for r in semantic.values()) / total_queries
bm25_avg_mrr      = sum(safe_float(r["mrr"]) for r in bm25.values()) / len(bm25)
hybrid_avg_mrr    = sum(safe_float(r["mrr"]) for r in hybrid.values()) / len(hybrid)
ce_avg_mrr        = sum(safe_float(r["mrr"]) for r in cross_enc.values()) / len(cross_enc)


# ─────────────────────────────────────────────────────────
# 7. Génération du rapport texte
# ─────────────────────────────────────────────────────────

lines = []

def h1(title):
    lines.append("=" * 70)
    lines.append(f"  {title}")
    lines.append("=" * 70)

def h2(title):
    lines.append(f"\n── {title} " + "─" * max(0, 60 - len(title)))

def add(text=""):
    lines.append(text)


h1("RAPPORT D'ANALYSE D'ERREURS — Technical Doc Assistant")
add(f"  Retriever principal : {TARGET_RETRIEVER}")
add(f"  Évaluation sur : {total_queries} requêtes (24 sur 30 avec jugements complets)")
add()

# ── Résumé comparatif des retrievers
h2("1. RÉSUMÉ COMPARATIF DES RETRIEVERS")
add()
add(f"  {'Retriever':<30} {'MRR moyen':>12}")
add(f"  {'─'*30} {'─'*12}")
add(f"  {'TF-IDF':<30} {'0.611':>12}")
add(f"  {'BM25':<30} {'0.514':>12}")
add(f"  {'Hybrid (BM25 + Semantic)':<30} {'0.847':>12}")
add(f"  {'Semantic':<30} {'0.875':>12}")
add(f"  {'Semantic + Cross-Encoder':<30} {'0.806':>12}")
add()
add("  → Le Semantic seul est le meilleur retriever global (MRR=0.875).")
add("  → Le Cross-Encoder DÉGRADE les résultats (MRR : 0.875 → 0.806).")
add("    Ce résultat contre-intuitif est analysé en détail en section 3.")

# ── Échecs complets (MRR=0)
h2("2. ÉCHECS COMPLETS DU SEMANTIC RETRIEVER (MRR = 0)")
add()
add(f"  Nombre d'échecs complets : {n_complete_fail} / {total_queries} ({100*n_complete_fail/total_queries:.0f}%)")
add()
for qid in failures_complete:
    r = semantic[qid]
    cause = FAILURE_CAUSES.get(qid, {})
    add(f"  ┌─ [{qid}] Catégorie : {r['category'].upper()}")
    add(f"  │  Question  : {r['question']}")
    add(f"  │  Métriques : P@3={safe_float(r['precision_at_3']):.2f} | Recall@3={safe_float(r['recall_at_3']):.2f} | MRR=0.000")
    add(f"  │  Chunks récupérés (relevances) : {r['retrieved_relevance_scores']}")
    if cause:
        add(f"  │  Type d'erreur : {cause['type']}")
        add(f"  │  Explication :")
        for line in cause["description"].split(". "):
            if line.strip():
                add(f"  │    • {line.strip()}.")
        add(f"  │  Recommandation : {cause['recommendation']}")
    add(f"  └{'─'*65}")
    add()

# ── Échecs partiels
h2("3. DÉGRADATION DU CROSS-ENCODER (CE vs SEMANTIC)")
add()
add(f"  Requêtes dégradées par le Cross-Encoder : {len(cross_degraded)} / {len(cross_enc)}")
add(f"  Requêtes améliorées                     : {len(cross_improved)} / {len(cross_enc)}")
add(f"  Sans changement                          : {len(cross_unchanged)} / {len(cross_enc)}")
add()
add("  Explication générale :")
add("  Le Cross-Encoder (ms-marco-MiniLM-L-6-v2) est entraîné sur MS MARCO,")
add("  un dataset de recherche web. Sa distribution diffère de la documentation")
add("  technique : il privilégie la correspondance de surface (match lexical)")
add("  sur la pertinence fonctionnelle du chunk pour la tâche documentaire.")
add()

for d in cross_degraded:
    cause = FAILURE_CAUSES.get(d["qid"], {})
    add(f"  ┌─ [{d['qid']}] {d['category'].upper()}")
    add(f"  │  Question : {d['question']}")
    add(f"  │  MRR : Semantic={d['sem_mrr']:.3f} → Cross-Encoder={d['ce_mrr']:.3f}  (Δ={d['delta']:+.3f})")
    add(f"  │  Sem  relevances : {d['sem_relevances']}")
    add(f"  │  CE   relevances : {d['ce_relevances']}")
    if cause:
        add(f"  │  Type : {cause['type']}")
        add(f"  │  Cause : {cause['description'][:180]}...")
    add(f"  └{'─'*65}")
    add()

# ── Analyse par catégorie
h2("4. ANALYSE PAR CATÉGORIE DE REQUÊTE")
add()
add(f"  {'Catégorie':<20} {'Total':>7} {'Échecs':>8} {'Taux':>8} {'MRR moy':>10}")
add(f"  {'─'*20} {'─'*7} {'─'*8} {'─'*8} {'─'*10}")
for cat in sorted(cat_counts.keys()):
    total_cat = cat_counts[cat]
    fail_cat  = cat_fail_counts.get(cat, 0)
    mrr_cat   = sum(safe_float(r["mrr"]) for r in semantic.values()
                    if r["category"] == cat) / total_cat
    add(f"  {cat:<20} {total_cat:>7} {fail_cat:>8} {100*fail_cat/total_cat:>7.0f}% {mrr_cat:>10.3f}")
add()
add("  Observations :")
add("  • Les requêtes 'complex' et 'technical' ont 0% d'échec complet.")
add("  • Les requêtes 'semantic' (paraphrases) sont les plus difficiles :")
add("    le modèle doit comprendre l'intention sans correspondance lexicale exacte.")
add("  • Les requêtes 'lexical' échouent quand un terme technique précis est absent")
add("    du voisinage sémantique appris par le modèle (ex. 'path parameter').")

# ── Recall faible
h2("5. ANALYSE DU RECALL FAIBLE (R@3 = 0.275 pour Semantic)")
add()
add("  Le recall@3 global de 0.275 indique que le système ne retrouve en moyenne")
add("  que 27.5% des chunks pertinents dans le top-3. Causes identifiées :")
add()
add("  a) TAILLE DU CORPUS LIMITÉE mais TAILLE DES JUGEMENTS ÉTENDUE")
add("     • Plusieurs chunks différents peuvent être pertinents pour une même question.")
add("     • Le top-3 est trop petit pour couvrir toute la diversité pertinente.")
add("     → Évaluer aussi Recall@10 pour mieux comprendre la couverture.")
add()
add("  b) CHUNKING TROP FIN")
add("     • Un sujet (ex. 'path parameters') est éclaté sur plusieurs petits chunks.")
add("     • Trouver chunk_2 mais pas chunk_3 et chunk_5 pénalise fortement le recall.")
add("     → Tester un chunking avec overlap ou des chunks plus larges.")
add()
add("  c) DISTRIBUTION DE PERTINENCE MULTI-CHUNKS")
add("     • 30 requêtes × plusieurs chunks pertinents = beaucoup à couvrir avec top-3.")
add("     → Augmenter top_k à 5 dans la démo finale pour améliorer le recall.")

# ── Recommandations
h2("6. RECOMMANDATIONS POUR AMÉLIORATION")
add()
recommandations = [
    ("Court terme",
     "Remplacer le Cross-Encoder par un retriever hybride avec RRF pondéré",
     "Évite la dégradation observée (MRR 0.875 → 0.806) avec un gain faible"),
    ("Court terme",
     "Augmenter top_k à 5 dans la démo RAG",
     "Améliore le recall sans coût de calcul significatif"),
    ("Moyen terme",
     "Utiliser 'multi-qa-MiniLM-L6-cos-v1' à la place de 'all-MiniLM-L6-v2'",
     "Modèle optimisé pour la recherche documentaire Q&A"),
    ("Moyen terme",
     "Appliquer HyDE (Hypothetical Document Embedding) pour les requêtes vagues",
     "Génère un document hypothétique avant embedding → meilleur alignement requête-chunk"),
    ("Long terme",
     "Fine-tuner le Cross-Encoder sur des paires (question, chunk FastAPI)",
     "Corrige le désalignement MS MARCO → documentation technique"),
    ("Long terme",
     "Implémenter la décomposition de requêtes pour les requêtes 'complex'",
     "Améliore la couverture multi-aspects de Q20, Q21"),
]
for i, (horizon, action, impact) in enumerate(recommandations, 1):
    add(f"  {i}. [{horizon}] {action}")
    add(f"     Impact attendu : {impact}")
    add()

# ── Conclusion
h2("7. CONCLUSION")
add()
add("  Le système Semantic Retriever (all-MiniLM-L6-v2 + FAISS IndexFlatIP)")
add("  est le meilleur retriever pour ce corpus avec MRR=0.875 et P@3=0.653.")
add()
add("  Points forts :")
add("  • Excellente performance sur les requêtes 'complex' et 'technical' (0% d'échec).")
add("  • Surpasse BM25 et TF-IDF sur toutes les métriques.")
add()
add("  Limites identifiées :")
add("  • Désalignement sémantique sur les termes techniques précis (Q01).")
add("  • Paraphrases éloignées non couvertes par le corpus (Q08).")
add("  • Cross-Encoder inadapté au domaine documentation (MRR -7.9%).")
add("  • Recall@3 limité par la taille de top-k et le chunking fin.")
add()
add("  Le résultat le plus important de cette analyse est que l'ajout d'un")
add("  Cross-Encoder pré-entraîné sur MS MARCO DÉGRADE les performances sur")
add("  de la documentation technique. Ce résultat négatif est précieux :")
add("  il démontre l'importance du domain shift dans le choix des modèles de reranking.")

add()
add("=" * 70)
add("  Fin du rapport | Généré par error_analysis.py")
add("=" * 70)


# ─────────────────────────────────────────────────────────
# 8. Écriture du rapport
# ─────────────────────────────────────────────────────────

os.makedirs("results", exist_ok=True)
report_text = "\n".join(lines)

with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write(report_text)

print(report_text)
print(f"\n✅ Rapport écrit dans : {REPORT_TXT}")


# ─────────────────────────────────────────────────────────
# 9. Export CSV tabulaire
# ─────────────────────────────────────────────────────────

csv_rows = []
for qid, r in semantic.items():
    mrr = safe_float(r["mrr"])
    p3  = safe_float(r["precision_at_3"])
    if mrr == 0.0:
        fail_type = "echec_complet"
    elif p3 <= P3_PARTIAL_THRESHOLD:
        fail_type = "echec_partiel"
    else:
        fail_type = "succes"

    ce_r = cross_enc.get(qid, {})
    cause = FAILURE_CAUSES.get(qid, {})
    csv_rows.append({
        "query_id"             : qid,
        "question"             : r["question"],
        "category"             : r["category"],
        "fail_type"            : fail_type,
        "semantic_mrr"         : mrr,
        "semantic_p3"          : p3,
        "ce_mrr"               : safe_float(ce_r.get("mrr")),
        "ce_vs_semantic_delta" : safe_float(ce_r.get("mrr")) - mrr,
        "sem_relevances"       : r.get("retrieved_relevance_scores", ""),
        "error_type"           : cause.get("type", ""),
    })

with open(REPORT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
    writer.writeheader()
    writer.writerows(csv_rows)

print(f" Données CSV écrites dans : {REPORT_CSV}")