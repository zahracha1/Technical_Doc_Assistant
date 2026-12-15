
import time
from pathlib import Path

import pandas as pd

from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.evaluation.metrics import evaluate_one_query


JUDGMENTS_PATH = Path(
    "data/evaluation/relevance_judgments_completed.csv"
)

OUTPUT_DIR = Path("results")

TOP_K = 3
CANDIDATE_K = 10

RELEVANCE_THRESHOLD = 2


def to_bool(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true", "1", "yes", "oui"
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement des jugements...")

    judgments = pd.read_csv(JUDGMENTS_PATH)

    judgments["relevance_score"] = pd.to_numeric(
        judgments["relevance_score"],
        errors="raise"
    )

    queries = (
        judgments[
            [
                "query_id",
                "question",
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

    print("\nInitialisation des retrievers...")

    hybrid = HybridRetriever(k=60)

    semantic = hybrid.semantic

    cross_encoder = CrossEncoderReranker(
        semantic_retriever=semantic,
        candidate_k=CANDIDATE_K
    )

    results = []

    print("\nDébut de la comparaison...")

    for _, query_row in queries.iterrows():

        query_id = query_row["query_id"]
        question = query_row["question"]
        expected_answerable = query_row[
            "expected_answerable"
        ]

        print(f"\n{query_id} : {question}")

        query_judgments = judgments[
            judgments["query_id"] == query_id
        ]

        relevance_by_chunk = dict(
            zip(
                query_judgments["chunk_id"],
                query_judgments["relevance_score"]
            )
        )

        # ------------------------------------------------
        # 1. Semantic Retriever : Top 3
        # ------------------------------------------------

        start = time.perf_counter()

        semantic_results = semantic.search(
            question,
            top_k=TOP_K
        )

        semantic_latency = (
            time.perf_counter() - start
        ) * 1000

        semantic_ids = [
            item["chunk_id"]
            for item in semantic_results
        ]

        semantic_relevances = [
            relevance_by_chunk.get(chunk_id, 0)
            for chunk_id in semantic_ids
        ]

        # ------------------------------------------------
        # 2. Semantic Top 10 + Cross-Encoder Top 3
        # ------------------------------------------------

        start = time.perf_counter()

        cross_results = cross_encoder.search(
            question,
            top_k=TOP_K
        )

        cross_latency = (
            time.perf_counter() - start
        ) * 1000

        cross_ids = [
            item["chunk_id"]
            for item in cross_results
        ]

        cross_relevances = [
            relevance_by_chunk.get(chunk_id, 0)
            for chunk_id in cross_ids
        ]

        # ------------------------------------------------
        # 3. Calcul des métriques
        # ------------------------------------------------

        methods = {
            "Semantic": (
                semantic_ids,
                semantic_relevances,
                semantic_latency
            ),
            "Semantic + Cross-Encoder": (
                cross_ids,
                cross_relevances,
                cross_latency
            )
        }

        for method_name, (
            ranked_ids,
            ranked_relevances,
            latency
        ) in methods.items():

            row = {
                "query_id": query_id,
                "question": question,
                "method": method_name,
                "expected_answerable": expected_answerable,
                "retrieved_chunk_ids": ",".join(ranked_ids),
                "retrieved_relevance_scores": ",".join(
                    map(str, ranked_relevances)
                ),
                "latency_ms": latency
            }

            if expected_answerable:

                metrics = evaluate_one_query(
                    ranked_ids,
                    relevance_by_chunk,
                    k=TOP_K
                )

                row.update(metrics)

            else:

                row.update({
                    "precision_at_3": None,
                    "recall_at_3": None,
                    "mrr": None,
                    "ndcg_at_3": None
                })

            results.append(row)

            print(
                f"{method_name} | "
                f"chunks={ranked_ids} | "
                f"pertinence={ranked_relevances} | "
                f"temps={latency:.2f} ms"
            )

    # ------------------------------------------------
    # 4. Sauvegarde des résultats détaillés
    # ------------------------------------------------

    detailed_df = pd.DataFrame(results)

    detailed_path = (
        OUTPUT_DIR / "cross_encoder_comparison_per_query.csv"
    )

    detailed_df.to_csv(
        detailed_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ------------------------------------------------
    # 5. Calcul des moyennes
    # ------------------------------------------------

    answerable_df = detailed_df[
        detailed_df["expected_answerable"]
    ]

    summary = (
        answerable_df
        .groupby("method")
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
        OUTPUT_DIR / "cross_encoder_comparison_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== COMPARAISON FINALE ==========")

    print(summary.to_string(index=False))

    print("\nFichiers générés :")
    print(detailed_path)
    print(summary_path)


if __name__ == "__main__":
    main()
