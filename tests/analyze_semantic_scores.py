
import json
from pathlib import Path

import pandas as pd

from src.retrieval.semantic_retriever import SemanticRetriever


# ============================================================
# 1. Chemins des fichiers
# ============================================================

QUERIES_PATH = Path("data/evaluation/evaluation_queries.json")

JUDGMENTS_PATH = Path(
    "data/evaluation/relevance_judgments_completed.csv"
)

OUTPUT_PATH = Path(
    "results/semantic_score_analysis.csv"
)

TOP_K = 5


# ============================================================
# 2. Charger les questions
# ============================================================

with open(QUERIES_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

queries = dataset["queries"]

print(f"Nombre de questions chargées : {len(queries)}")


# ============================================================
# 3. Charger les jugements de pertinence
# ============================================================

judgments = pd.read_csv(JUDGMENTS_PATH)

required_columns = {
    "query_id",
    "chunk_id",
    "relevance_score",
    "expected_answerable",
}

missing_columns = required_columns - set(judgments.columns)

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans le fichier de jugements : "
        f"{missing_columns}"
    )

# Création d'un dictionnaire :
# (query_id, chunk_id) -> relevance_score

relevance_map = {}

for _, row in judgments.iterrows():

    key = (
        str(row["query_id"]),
        str(row["chunk_id"])
    )

    relevance_map[key] = int(row["relevance_score"])


# ============================================================
# 4. Initialiser le Semantic Retriever
# ============================================================

print("\nInitialisation du Semantic Retriever...")

retriever = SemanticRetriever()

print("Retriever prêt.\n")


# ============================================================
# 5. Analyser chaque question
# ============================================================

analysis_results = []

for query in queries:

    query_id = query["query_id"]
    question = query["question"]
    category = query["category"]
    expected_answerable = query["expected_answerable"]

    print("=" * 80)
    print(f"Question : {query_id}")
    print(question)

    # Recherche des 5 meilleurs chunks
    results = retriever.search(
        question,
        top_k=TOP_K
    )

    row = {
        "query_id": query_id,
        "category": category,
        "question": question,
        "expected_answerable": expected_answerable,
    }

    relevant_count = 0
    top_relevance_scores = []

    # ========================================================
    # 6. Extraire les résultats Top 1 à Top 5
    # ========================================================

    for rank in range(1, TOP_K + 1):

        if rank <= len(results):

            result = results[rank - 1]

            chunk_id = str(result["chunk_id"])
            similarity_score = float(result["score"])

            relevance_score = relevance_map.get(
                (str(query_id), chunk_id),
                -1
            )

            if relevance_score >= 2:
                relevant_count += 1

            top_relevance_scores.append(relevance_score)

            row[f"top{rank}_score"] = similarity_score
            row[f"top{rank}_chunk_id"] = chunk_id
            row[f"top{rank}_document"] = result["document_title"]
            row[f"top{rank}_relevance"] = relevance_score

            print(
                f"Top {rank} | "
                f"similarité={similarity_score:.4f} | "
                f"pertinence={relevance_score} | "
                f"chunk={chunk_id}"
            )

        else:

            row[f"top{rank}_score"] = None
            row[f"top{rank}_chunk_id"] = None
            row[f"top{rank}_document"] = None
            row[f"top{rank}_relevance"] = None

    # ========================================================
    # 7. Informations complémentaires
    # ========================================================

    row["relevant_chunks_top5"] = relevant_count

    # Au moins un chunk de pertinence 2 ou 3
    row["has_relevant_chunk_top5"] = relevant_count > 0

    # Score du meilleur résultat
    row["max_similarity_score"] = (
        results[0]["score"] if results else None
    )

    analysis_results.append(row)


# ============================================================
# 8. Créer le DataFrame
# ============================================================

df = pd.DataFrame(analysis_results)


# ============================================================
# 9. Sauvegarder les résultats
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 80)
print("ANALYSE TERMINÉE")
print("=" * 80)

print(f"Questions analysées : {len(df)}")
print(f"Fichier généré : {OUTPUT_PATH}")


# ============================================================
# 10. Résumé In-Corpus / Out-of-Corpus
# ============================================================

print("\n=== RÉSUMÉ PAR GROUPE ===")

summary = df.groupby("expected_answerable").agg(
    number_of_questions=("query_id", "count"),
    average_top1_score=("top1_score", "mean"),
    average_top5_score=("top5_score", "mean"),
    min_top1_score=("top1_score", "min"),
    max_top1_score=("top1_score", "max"),
    questions_with_relevant_chunk=(
        "has_relevant_chunk_top5",
        "sum"
    ),
)

print(summary.round(4).to_string())


# ============================================================
# 11. Affichage des 30 questions
# ============================================================

print("\n=== SCORES DES 30 QUESTIONS ===")

columns_to_display = [
    "query_id",
    "expected_answerable",
    "top1_score",
    "top2_score",
    "top3_score",
    "top1_relevance",
    "top2_relevance",
    "top3_relevance",
    "relevant_chunks_top5",
]

print(
    df[columns_to_display]
    .round(4)
    .to_string(index=False)
)

print("\nFichier CSV prêt pour l'analyse.")
