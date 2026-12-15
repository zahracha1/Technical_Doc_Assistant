
from src.rag.rag_pipeline import RAGPipeline


# 1. Initialiser le pipeline
rag = RAGPipeline()

# 2. Poser une question
question = "How can I declare a path parameter in FastAPI?"

# 3. Exécuter le pipeline
result = rag.ask(question)

# 4. Afficher la réponse
print("\n========== QUESTION ==========")
print(result["question"])

print("\n========== REPONSE DU LLM ==========")
print(result["answer"])

# 5. Afficher les sources
print("\n========== SOURCES RETROUVEES ==========")

for source in result["sources"]:

    print("\nChunk ID :", source["chunk_id"])
    print("Document :", source["document_title"])
    print("Fichier :", source["filename"])
    print("Score :", round(source["score"], 4))

# 6. Vérifications
print("\n========== VERIFICATIONS ==========")

print("Question présente :", bool(result["question"]))
print("Réponse présente :", bool(result["answer"]))
print("Sources retrouvées :", len(result["sources"]))
