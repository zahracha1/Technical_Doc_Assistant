
import time
import pandas as pd

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever


# Questions et documents attendus
TEST_QUESTIONS = [
    {
        "question": "How can I declare a path parameter in FastAPI?",
        "expected": ["Path Params"]
    },
    {
        "question": "How are errors handled in FastAPI?",
        "expected": ["Handling Errors"]
    },
    {
        "question": "How can I define query parameters?",
        "expected": ["Query Params"]
    },
    {
        "question": "How do I create a request body?",
        "expected": ["Body"]
    },
    {
        "question": "What is a Python exception?",
        "expected": ["Built-in Exceptions"]
    },
    {
        "question": "How can I manage exceptions in my application?",
        "expected": ["Built-in Exceptions", "Handling Errors"]
    }
]


def evaluate_results(results, expected_documents, top_k=3):

    top_results = results[:top_k]

    # Un résultat est jugé pertinent si son titre correspond
    # à l'un des documents attendus.
    relevant = []

    for result in top_results:

        title = result["document_title"].lower()

        is_relevant = any(
            expected.lower() in title
            for expected in expected_documents
        )

        relevant.append(is_relevant)

    # Precision@3
    precision = sum(relevant) / top_k

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, is_relevant in enumerate(relevant, start=1):

        if is_relevant:
            reciprocal_rank = 1 / rank
            break

    return precision, reciprocal_rank


def run_comparison():

    print("Chargement du moteur BM25...")
    bm25 = BM25Retriever()

    print("\nChargement du moteur sémantique...")
    semantic = SemanticRetriever()

    all_results = []

    engines = {
        "BM25": bm25,
        "Semantic": semantic
    }

    for test in TEST_QUESTIONS:

        question = test["question"]
        expected = test["expected"]

        print("\n" + "=" * 80)
        print("QUESTION :", question)
        print("=" * 80)

        for engine_name, engine in engines.items():

            # Mesure du temps de recherche uniquement
            start = time.perf_counter()

            results = engine.search(question, top_k=3)

            elapsed = time.perf_counter() - start

            precision, rr = evaluate_results(
                results,
                expected,
                top_k=3
            )

            all_results.append({
                "Question": question,
                "Moteur": engine_name,
                "Precision@3": precision,
                "RR": rr,
                "Temps (ms)": elapsed * 1000
            })

            print(f"\n--- {engine_name} ---")
            print("Precision@3 :", round(precision, 3))
            print("RR :", round(rr, 3))
            print("Temps (ms) :", round(elapsed * 1000, 3))

            for rank, result in enumerate(results, start=1):

                print(f"\nRang {rank}")
                print("Document :", result["document_title"])
                print("Score :", round(result["score"], 4))
                print("Chunk :", result["chunk_id"])

    # Création du tableau de résultats
    df = pd.DataFrame(all_results)

    print("\n" + "=" * 80)
    print("RESULTATS DETAILLES")
    print("=" * 80)

    print(df.to_string(index=False))

    # Moyennes par moteur
    summary = df.groupby("Moteur").agg({
        "Precision@3": "mean",
        "RR": "mean",
        "Temps (ms)": "mean"
    }).reset_index()

    print("\n" + "=" * 80)
    print("RESULTATS MOYENS")
    print("=" * 80)

    print(summary.to_string(index=False))

    # Sauvegarde des résultats
    df.to_csv(
        "results/comparison_results.csv",
        index=False,
        encoding="utf-8"
    )

    summary.to_csv(
        "results/comparison_summary.csv",
        index=False,
        encoding="utf-8"
    )

    print("\nFichiers générés :")
    print("- results/comparison_results.csv")
    print("- results/comparison_summary.csv")


if __name__ == "__main__":
    run_comparison()
