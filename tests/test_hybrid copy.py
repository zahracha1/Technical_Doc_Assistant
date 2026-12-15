from src.retrieval.hybrid_retriever import HybridRetriever


TEST_QUESTIONS = [
    "How can I declare a path parameter in FastAPI?",
    "How are errors handled in FastAPI?",
    "How can I define query parameters?",
    "How do I create a request body?",
    "What is a Python exception?",
    "How can I manage exceptions in my application?"
]


def run_tests():

    retriever = HybridRetriever()

    for question in TEST_QUESTIONS:

        print("\n" + "=" * 80)
        print("QUESTION :", question)
        print("=" * 80)

        results = retriever.search(
            question,
            top_k=3,
            candidate_k=10
        )

        for rank, result in enumerate(results, start=1):

            print(f"\nRang {rank}")
            print("Document :", result["document_title"])
            print("Chunk :", result["chunk_id"])
            print("Score RRF :", round(result["score"], 6))


if __name__ == "__main__":
    run_tests()