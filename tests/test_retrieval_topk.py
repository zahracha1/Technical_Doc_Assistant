
import json
from pathlib import Path

from src.retrieval.semantic_retriever import SemanticRetriever


QUERIES = {
    "Q01": "How can I declare a path parameter in FastAPI?",
    "Q05": "How can Python exceptions be handled?",
    "Q06": "What are the built-in Python exceptions?",
    "Q11": "What happens when Python encounters an exceptional situation?",
    "Q17": "How can I use try and except to handle an exception in Python?",
    "Q20": "How can I define an endpoint, receive data and handle errors?",
    "Q21": "How can I retrieve a user by ID and validate the received ID?",
    "Q22": "How can I create a user API with GET and POST operations?",
    "Q13": "How can I create an endpoint that receives a user ID in the URL?",
    "Q19": "What is the difference between path parameters and query parameters?"
}


def main():
    print("=" * 75)
    print("DIAGNOSTIC RETRIEVAL : COMPARAISON TOP_K = 3 ET TOP_K = 5")
    print("=" * 75)

    retriever = SemanticRetriever()
    results_to_save = []

    for query_id, question in QUERIES.items():
        print("\n" + "=" * 75)
        print(f"{query_id} : {question}")

        for top_k in [3, 5]:
            results = retriever.search(question, top_k=top_k)

            print(f"\n--- TOP_K = {top_k} ---")

            for rank, result in enumerate(results, start=1):
                chunk_id = result.get("chunk_id")
                score = result.get("score")

                print(
                    f"{rank}. {chunk_id} "
                    f"| Score : {score:.4f}"
                )

                results_to_save.append({
                    "query_id": query_id,
                    "question": question,
                    "top_k": top_k,
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "document_title": result.get("document_title"),
                    "score": score,
                    "content": result.get("content", "")
                })

    output = Path("results/retrieval_topk_diagnostic.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", encoding="utf-8") as f:
        json.dump(
            results_to_save,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 75)
    print("EXPERIMENTATION TERMINEE")
    print(f"Résultats sauvegardés dans : {output}")
    print("=" * 75)


if __name__ == "__main__":
    main()
