
from src.retrieval.semantic_retriever import SemanticRetriever

retriever = SemanticRetriever()

queries = [
    "How can I send additional information to an API using the URL?",
    "How to use query parameters in FastAPI?",
    "How can I pass parameters through a URL using query parameters?",
    "How do query parameters work in FastAPI?",
    "How to send data in a URL using question marks and key value pairs?"
]

for query in queries:
    print("\n" + "=" * 80)
    print("QUESTION :", query)
    print("=" * 80)

    results = retriever.search(query, top_k=10)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank       : {rank}")
        print(f"Chunk ID   : {result['chunk_id']}")
        print(f"Document   : {result['document_title']}")
        print(f"Score      : {result['score']:.4f}")
        print(f"Content    : {result['content'][:350]}")
