
import json
import pandas as pd
import sys
import sys

# Forcer l'encodage UTF-8 pour la sortie
sys.stdout.reconfigure(encoding="utf-8")
# Charger les questions
with open(
    "data/evaluation/evaluation_queries.json",
    "r",
    encoding="utf-8"
) as f:
    evaluation_data = json.load(f)

# Charger les chunks et les jugements
chunks = pd.read_csv(
    "data/evaluation/chunks_catalog.csv"
)

judgments = pd.read_csv(
    "data/evaluation/relevance_judgments_completed.csv"
)

# Examiner uniquement Q03 à Q24
for question in evaluation_data["queries"]:
    query_id = question["query_id"]

    if query_id < "Q23" or query_id > "Q24":
        continue

    print("\n" + "=" * 100)
    print(f"QUESTION : {query_id}")
    print(f"Catégorie : {question['category']}")
    print(f"Question : {question['question']}")
    print("=" * 100)

    # Récupérer les chunks pertinents (score >= 2)
    relevant = judgments[
        (judgments["query_id"] == query_id) &
        (judgments["relevance_score"] >= 2)
    ].sort_values(
        "relevance_score",
        ascending=False
    )

    if relevant.empty:
        print("Aucun chunk pertinent trouvé.")
        continue

    for _, judgment in relevant.iterrows():
        chunk_id = judgment["chunk_id"]
        score = judgment["relevance_score"]

        chunk = chunks[chunks["chunk_id"] == chunk_id]

        if chunk.empty:
            continue

        chunk = chunk.iloc[0]

        print("\n" + "-" * 80)
        print(f"CHUNK ID : {chunk_id}")
        print(f"SCORE : {score}")
        print(f"DOCUMENT : {chunk['document_title']}")
        print("-" * 80)
        print(chunk["content"])
        print()
