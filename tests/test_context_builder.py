
from src.retrieval.semantic_retriever import SemanticRetriever
from src.rag.context_builder import build_context

# 1. Initialiser le retriever
retriever = SemanticRetriever()

# 2. Définir la question
question = "How can I declare a path parameter in FastAPI?"

# 3. Récupérer les 3 meilleurs chunks
results = retriever.search(question, top_k=3)

# 4. Construire le contexte documentaire
context = build_context(results)

# 5. Afficher le contexte
print("\n========== CONTEXTE RAG ==========\n")
print(context)

# 6. Afficher quelques statistiques
print("\n========== STATISTIQUES ==========")
print("Nombre de chunks :", len(results))
print("Longueur du contexte :", len(context), "caractères")
