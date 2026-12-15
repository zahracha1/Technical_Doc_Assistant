
import json
import time
from pathlib import Path

from src.rag.rag_pipeline import RAGPipeline


QUERIES_FILE = Path("data/evaluation/evaluation_queries.json")

OUTPUT_FILE = Path(
    "results/rag_generation_results_q10_q11_q12_q13_q14.json"
)

# Questions à réexécuter
SELECTED_IDS = {"Q10", "Q11", "Q12", "Q13", "Q14"}


def main():

    print("=" * 65)
    print("EVALUATION PARTIELLE DE LA GENERATION RAG")
    print("=" * 65)

    # 1. Charger les questions
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_queries = data["queries"]

    selected_queries = [
        query
        for query in all_queries
        if query["query_id"] in SELECTED_IDS
    ]

    # Vérifier que les trois questions existent
    found_ids = {query["query_id"] for query in selected_queries}
    missing_ids = SELECTED_IDS - found_ids

    if missing_ids:
        raise ValueError(
            f"Questions introuvables : {missing_ids}"
        )

    print(f"\nQuestions sélectionnées : {len(selected_queries)}")
    print("Identifiants :", ", ".join(
        query["query_id"] for query in selected_queries
    ))

    # 2. Initialiser le pipeline avec un timeout de 600 secondes
    print("\nInitialisation du pipeline RAG...")

    pipeline = RAGPipeline(request_timeout=600)

    results = []

    # 3. Exécuter uniquement les questions sélectionnées
    for index, query in enumerate(selected_queries, start=1):

        query_id = query["query_id"]
        question = query["question"]

        print("\n" + "-" * 65)
        print(f"[{index}/{len(selected_queries)}] {query_id}")
        print(f"Question : {question}")

        start_time = time.perf_counter()

        try:
            rag_result = pipeline.ask(question)

            elapsed = time.perf_counter() - start_time

            record = {
                "query_id": query_id,
                "question": question,
                "category": query.get("category"),
                "expected_answerable": query.get(
                    "expected_answerable"
                ),
                "answer": rag_result.get("answer"),
                "sources": rag_result.get("sources", []),
                "execution_time_seconds": round(elapsed, 3),
                "status": "success",
                "error": None
            }

            print("\nRéponse générée :")
            print(record["answer"])

            print(
                f"\nNombre de sources : {len(record['sources'])}"
            )

            print(f"Temps : {elapsed:.2f} secondes")

        except Exception as e:

            elapsed = time.perf_counter() - start_time

            record = {
                "query_id": query_id,
                "question": question,
                "category": query.get("category"),
                "expected_answerable": query.get(
                    "expected_answerable"
                ),
                "answer": None,
                "sources": [],
                "execution_time_seconds": round(elapsed, 3),
                "status": "error",
                "error": str(e)
            }

            print(f"\nERREUR : {e}")

        results.append(record)

        # Sauvegarder après chaque question
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(
                results,
                f,
                ensure_ascii=False,
                indent=4
            )

        print(f"\nRésultat de {query_id} sauvegardé.")

    # 4. Résumé final
    successful = sum(
        1 for result in results
        if result["status"] == "success"
    )

    failed = len(results) - successful

    print("\n" + "=" * 65)
    print("EVALUATION PARTIELLE TERMINEE")
    print("=" * 65)

    print(f"Questions traitées : {len(results)}")
    print(f"Succès : {successful}")
    print(f"Erreurs : {failed}")

    print(f"\nFichier sauvegardé : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
