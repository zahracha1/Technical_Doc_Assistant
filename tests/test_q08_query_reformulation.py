import requests

from src.retrieval.semantic_retriever import SemanticRetriever
from src.rag.context_builder import build_context
from src.rag.prompt_builder import build_prompt


# Question originale posée par l'utilisateur
original_question = (
    "How can I send additional information to an API using the URL?"
)

# Question reformulée uniquement pour la recherche
retrieval_query = (
    "How can I pass parameters through a URL using query parameters?"
)

print("=" * 80)
print("TEST Q08 - QUERY REFORMULATION")
print("=" * 80)

# 1. Initialiser le retriever
retriever = SemanticRetriever()

# 2. Effectuer la recherche avec la question reformulée
print("\n[1/4] Recherche avec la question reformulée...")

results = retriever.search(
    retrieval_query,
    top_k=3
)

# Afficher les sources
print("\nSources retrouvées :")

for rank, result in enumerate(results, start=1):
    print(f"\nRank : {rank}")
    print(f"Chunk : {result['chunk_id']}")
    print(f"Score : {result['score']:.4f}")

# 3. Construire le contexte documentaire
print("\n[2/4] Construction du contexte...")

context = build_context(results)

# 4. Construire le prompt avec la question originale
print("\n[3/4] Construction du prompt...")

messages = build_prompt(
    original_question,
    context
)

# 5. Appeler Ollama
print("\n[4/4] Génération de la réponse...")

payload = {
    "model": "qwen3:1.7b",
    "messages": messages,
    "stream": False,
    "options": {
        "temperature": 0.1
    }
}

response = requests.post(
    "http://localhost:11434/api/chat",
    json=payload,
    timeout=300
)

response.raise_for_status()

data = response.json()

answer = data["message"]["content"]

print("\nQUESTION ORIGINALE :")
print(original_question)

print("\nQUESTION UTILISÉE POUR LA RECHERCHE :")
print(retrieval_query)

print("\nRÉPONSE GÉNÉRÉE :")
print(answer)