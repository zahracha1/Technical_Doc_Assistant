
from src.retrieval.semantic_retriever import SemanticRetriever


def main():

    retriever = SemanticRetriever()

    questions = [
        "How can I declare a path parameter in FastAPI?",
        "How are errors handled in FastAPI?",
        "How can I define query parameters?",
        "How do I create a request body?",
        "What is a Python exception?"
    ]

    for question in questions:

        print("\n" + "=" * 80)
        print("QUESTION :", question)
        print("=" * 80)

        results = retriever.search(question, top_k=5)

        for rank, result in enumerate(results, start=1):

            print(f"\n--- RESULTAT {rank} ---")
            print("Score :", round(result["score"], 4))
            print("Document :", result["document_title"])
            print("Chunk ID :", result["chunk_id"])
            print("Source :", result["source"])

            print("\nContenu :")
            print(result["content"][:700])


if __name__ == "__main__":
    main()
