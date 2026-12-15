
from src.retrieval.semantic_retriever import SemanticRetriever
from src.rag.context_builder import build_context
from src.rag.prompt_builder import build_prompt

# 1. Initialiser le retriever
retriever = SemanticRetriever()

# 2. Définir la question
question = "How can I declare a path parameter in FastAPI?"

# 3. Rechercher les documents
results = retriever.search(question, top_k=3)

# 4. Construire le contexte
context = build_context(results)

# 5. Construire le prompt
messages = build_prompt(question, context)

# 6. Afficher les messages
print("\n========== SYSTEM PROMPT ==========\n")
print(messages[0]["content"])

print("\n========== USER PROMPT ==========\n")
print(messages[1]["content"])

# 7. Vérifier la structure
print("\n========== VERIFICATION ==========")

print("Nombre de messages :", len(messages))
print("Premier rôle :", messages[0]["role"])
print("Deuxième rôle :", messages[1]["role"])

print("Question présente :",
      question in messages[1]["content"])

print("Contexte présent :",
      context in messages[1]["content"])
