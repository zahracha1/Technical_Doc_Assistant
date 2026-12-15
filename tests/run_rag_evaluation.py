import json
import time
from pathlib import Path

from src.rag.rag_pipeline import RAGPipeline


QUERIES_FILE = Path("data/evaluation/evaluation_queries.json")
OUTPUT_FILE = Path("results/rag_generation_results3.json")


def main():
    print("=" * 65)
    print("EVALUATION DE LA GENERATION RAG")
    print("=" * 65)

    # Charger les questions
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    queries = data["queries"]
    print(f"\nNombre de questions : {len(queries)}")

    # Initialiser le pipeline
    print("\nInitialisation du pipeline RAG...")
    pipeline = RAGPipeline()

    results = []

    # Exécuter le pipeline pour chaque question
    for index, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]

        print("\n" + "-" * 65)
        print(f"[{index}/{len(queries)}] {query_id} : {question}")

        start_time = time.perf_counter()

        try:
            rag_result = pipeline.ask(question)
            elapsed = time.perf_counter() - start_time

            record = {
                "query_id": query_id,
                "question": question,
                "category": query.get("category"),
                "expected_answerable": query.get("expected_answerable"),
                "answer": rag_result.get("answer"),
                "sources": rag_result.get("sources", []),
                "execution_time_seconds": round(elapsed, 3),
                "status": "success",
                "error": None
            }

            print("\nRéponse générée :")
            print(record["answer"])
            print(f"\nNombre de sources récupérées : {len(record['sources'])}")
            print(f"Temps d'exécution : {elapsed:.2f} secondes")

        except Exception as e:
            elapsed = time.perf_counter() - start_time

            record = {
                "query_id": query_id,
                "question": question,
                "category": query.get("category"),
                "expected_answerable": query.get("expected_answerable"),
                "answer": None,
                "sources": [],
                "execution_time_seconds": round(elapsed, 3),
                "status": "error",
                "error": str(e)
            }

            print(f"\nERREUR : {e}")

        results.append(record)

        # Sauvegarde après chaque question pour ne pas perdre les résultats
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)

    # Résumé final
    successful = sum(1 for r in results if r["status"] == "success")
    failed = len(results) - successful

    print("\n" + "=" * 65)
    print("EVALUATION TERMINEE")
    print("=" * 65)
    print(f"Questions traitées : {len(results)}")
    print(f"Succès : {successful}")
    print(f"Erreurs : {failed}")
    print(f"Résultats sauvegardés dans : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
