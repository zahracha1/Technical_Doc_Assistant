
from src.retrieval.semantic_retriever import SemanticRetriever

# 1. Initialiser notre Semantic Retriever
retriever = SemanticRetriever()

# 2. Poser une question
question = "How can I declare a path parameter in FastAPI?"

# 3. Rechercher les 3 chunks les plus pertinents
results = retriever.search(question, top_k=3)

# 4. Afficher la structure réelle des résultats
print("\n===== STRUCTURE DES RESULTATS =====")
print("Type de results :", type(results))
print("Nombre de résultats :", len(results))

# 5. Inspecter chaque chunk
for i, result in enumerate(results, start=1):

    print(f"\n{'=' * 60}")
    print(f"CHUNK {i}")
    print('=' * 60)

    print("Type :", type(result))

    if isinstance(result, dict):

        print("Clés disponibles :", list(result.keys()))

        for key, value in result.items():

            if isinstance(value, str) and len(value) > 1000:
                value = value[:1000] + "..."

            print(f"\n{key} :")
            print(value)

    else:
        print(result)
