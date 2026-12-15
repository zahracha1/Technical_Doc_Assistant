
import time
from pathlib import Path

import pandas as pd

from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.evaluation.metrics import evaluate_one_query


JUDGMENTS_PATH = Path(
    "data/evaluation/relevance_judgments_completed2.csv"
)

OUTPUT_DIR = Path("results")

TOP_K = 3


def to_bool(value):
    """Convertit correctement les valeurs booléennes du CSV."""

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true", "1", "yes", "oui"
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement des jugements de pertinence...")

    judgments = pd.read_csv(JUDGMENTS_PATH)

    required_columns = {
        "query_id",
        "question",
        "category",
        "expected_answerable",
        "chunk_id",
        "relevance_score"
    }

    missing = required_columns - set(judgments.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans le CSV : {missing}"
        )

    judgments["relevance_score"] = pd.to_numeric(
        judgments["relevance_score"],
        errors="raise"
    )

    # Une ligne de métadonnées par question.
    queries = (
        judgments[
            [
                "query_id",
                "question",
                "category",
                "expected_answerable"
            ]
        ]
        .drop_duplicates(subset=["query_id"])
        .copy()
    )

    queries["expected_answerable"] = (
        queries["expected_answerable"].apply(to_bool)
    )

    print(f"Nombre de questions : {len(queries)}")

    # Construire le moteur hybride une seule fois.
    # On réutilise ses deux moteurs internes pour éviter
    # de charger deux fois le modèle Sentence Transformer.
    print("\nInitialisation des retrievers...")

    hybrid = HybridRetriever(k=60)

    # Initialiser TF-IDF
    tfidf = TFIDFRetriever()

    # Initialiser Cross-Encoder en réutilisant Semantic
    cross_encoder = CrossEncoderReranker(
    semantic_retriever=hybrid.semantic,
    candidate_k=10
)

    retrievers = {
        "BM25": hybrid.bm25,
        "Semantic": hybrid.semantic,
        "Hybrid": hybrid,
        "TF-IDF": tfidf,
        "Semantic + Cross-Encoder": cross_encoder
    }

    print("\nDébut de l'évaluation...")

    per_query_results = []

    for _, query_row in queries.iterrows():

        query_id = query_row["query_id"]
        question = query_row["question"]
        category = query_row["category"]

        expected_answerable = query_row[
            "expected_answerable"
        ]

        print(f"\nQuestion : {query_id}")
        print(question)

        # Tous les jugements associés à cette question.
        query_judgments = judgments[
            judgments["query_id"] == query_id
        ]

        # Dictionnaire : chunk_id -> relevance_score
        relevance_by_chunk = dict(
            zip(
                query_judgments["chunk_id"],
                query_judgments["relevance_score"]
            )
        )

        for retriever_name, retriever in retrievers.items():

            start_time = time.perf_counter()

            retrieved_results = retriever.search(
                question,
                top_k=TOP_K
            )

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            ranked_chunk_ids = [
                result["chunk_id"]
                for result in retrieved_results
            ]

            retrieved_scores = [
                result["score"]
                for result in retrieved_results
            ]

            # Scores de pertinence des chunks retournés,
            # dans le même ordre que le classement.
            ranked_relevances = [
                relevance_by_chunk.get(chunk_id, 0)
                for chunk_id in ranked_chunk_ids
            ]

            result_row = {
                "query_id": query_id,
                "question": question,
                "category": category,
                "retriever": retriever_name,
                "expected_answerable": expected_answerable,
                "retrieved_chunk_ids": ",".join(
                    ranked_chunk_ids
                ),
                "retrieved_relevance_scores": ",".join(
                    map(str, ranked_relevances)
                ),
                "retriever_scores": ",".join(
                    map(str, retrieved_scores)
                ),
                "latency_ms": elapsed_ms
            }

            if expected_answerable:

                metrics = evaluate_one_query(
                    ranked_chunk_ids,
                    relevance_by_chunk,
                    k=TOP_K
                )
                print("DEBUG - métriques calculées :", metrics)

                result_row.update(metrics)

            else:

                # Les questions hors corpus n'ont pas de
                # chunks pertinents : les métriques de
                # classement classiques ne s'appliquent pas.
                result_row.update({
                    "precision_at_3": None,
                    "recall_at_3": None,
                    "mrr": None,
                    "ndcg_at_3": None
                })

            per_query_results.append(result_row)

            print(
                f"{retriever_name} : "
                f"chunks={ranked_chunk_ids} | "
                f"pertinence={ranked_relevances} | "
                f"temps={elapsed_ms:.2f} ms"
            )

    # Résultats détaillés.
    per_query_df = pd.DataFrame(per_query_results)

    per_query_path = (
        OUTPUT_DIR / "retriever_evaluation_per_query.csv"
    )

    per_query_df.to_csv(
        per_query_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Moyennes calculées uniquement sur les questions
    # pour lesquelles une réponse existe dans le corpus.
    answerable_results = per_query_df[
        per_query_df["expected_answerable"]
    ]

    summary = (
        answerable_results
        .groupby("retriever")
        .agg({
            "precision_at_3": "mean",
            "recall_at_3": "mean",
            "mrr": "mean",
            "ndcg_at_3": "mean",
            "latency_ms": "mean"
        })
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR / "retriever_evaluation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== RÉSULTATS MOYENS ==========")
    print(summary.to_string(index=False))

    print("\nFichiers générés :")
    print(per_query_path)
    print(summary_path)


if __name__ == "__main__":
    main()
