
from src.retrieval.semantic_retriever import SemanticRetriever


# Questions originales et reformulations candidates.
# Les reformulations sont des hypothèses à tester,
# pas encore des modifications définitives du projet.

tests = {
    "Q12": {
        "original": "How can I validate incoming values in a FastAPI endpoint?",
        "reformulated": (
            "How does FastAPI validate incoming request data "
            "using Python type annotations and Pydantic models?"
        )
    },

    "Q16": {
        "original": "How can I customize the response returned when an error occurs?",
        "reformulated": (
            "How can I handle HTTP errors and customize exception "
            "responses in FastAPI using HTTPException and exception handlers?"
        )
    },

    "Q20": {
        "original": "How can I define an endpoint, receive data and handle errors?",
        "reformulated": (
            "How can I create a FastAPI endpoint that receives a request "
            "body and handles errors using HTTPException?"
        )
    },

    "Q21": {
        "original": "How can I retrieve a user by ID and validate the received ID?",
        "reformulated": (
            "How can I define a FastAPI endpoint with an integer user_id "
            "path parameter and validate its value?"
        )
    }
}


def display_results(retriever, query, label, top_k=10):

    print(f"\n--- {label} ---")
    print("Query:", query)

    results = retriever.search(query, top_k=top_k)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank       : {rank}")
        print(f"Chunk ID   : {result['chunk_id']}")
        print(f"Document   : {result['document_title']}")
        print(f"Score      : {result['score']:.4f}")

        content = result["content"].replace("\n", " ")

        print(f"Content    : {content[:300]}")

    return results


def main():

    print("=" * 90)
    print("COMPARISON RETRIEVAL : ORIGINAL VS REFORMULATION")
    print("=" * 90)

    retriever = SemanticRetriever()

    for query_id, test in tests.items():

        print("\n\n" + "=" * 90)
        print(f"QUESTION {query_id}")
        print("=" * 90)

        original_results = display_results(
            retriever,
            test["original"],
            "TEST A - QUESTION ORIGINALE",
            top_k=10
        )

        reformulated_results = display_results(
            retriever,
            test["reformulated"],
            "TEST B - QUESTION REFORMULEE",
            top_k=10
        )

        # Comparaison des identifiants retrouvés dans le Top 3
        original_top3 = {
            result["chunk_id"]
            for result in original_results[:3]
        }

        reformulated_top3 = {
            result["chunk_id"]
            for result in reformulated_results[:3]
        }

        print("\n--- COMPARAISON TOP 3 ---")

        print("Chunks communs :")
        print(original_top3 & reformulated_top3)

        print("\nChunks uniquement dans le test original :")
        print(original_top3 - reformulated_top3)

        print("\nChunks uniquement dans le test reformulé :")
        print(reformulated_top3 - original_top3)


if __name__ == "__main__":
    main()
