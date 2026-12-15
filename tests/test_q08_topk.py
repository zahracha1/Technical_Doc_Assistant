from src.rag.rag_pipeline import RAGPipeline

question = "How can I send additional information to an API using the URL?"

print("=" * 80)
print("TEST Q08 AVEC TOP_K = 6")
print("=" * 80)

pipeline = RAGPipeline(top_k=6)

result = pipeline.ask(question)

print("\nQUESTION :")
print(result["question"])

print("\nREPONSE GENERÉE :")
print(result["answer"])

print("\nSOURCES RETROUVÉES :")

for source in result["sources"]:
    print(
        f"- {source['chunk_id']} "
        f"(score : {source['score']:.4f})"
    )