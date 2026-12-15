
import requests

from src.retrieval.semantic_retriever import SemanticRetriever
from src.rag.context_builder import build_context
from src.rag.prompt_builder import build_prompt


# Configuration identique au pipeline original
MODEL = "qwen3:1.7b"
OLLAMA_URL = "http://localhost:11434/api/chat"
TOP_K = 3
TEMPERATURE = 0.1


# Questions et reformulations utilisées dans
# les expériences précédentes
TESTS = {
    "Q12": {
        "question": (
            "How can I validate incoming values "
            "in a FastAPI endpoint?"
        ),
        "reformulated": (
            "How does FastAPI validate incoming request data "
            "using Python type annotations and Pydantic models?"
        )
    },

    "Q16": {
        "question": (
            "How can I customize the response returned "
            "when an error occurs?"
        ),
        "reformulated": (
            "How can I handle HTTP errors and customize exception "
            "responses in FastAPI using HTTPException "
            "and exception handlers?"
        )
    },

    "Q20": {
        "question": (
            "How can I define an endpoint, receive data "
            "and handle errors?"
        ),
        "reformulated": (
            "How can I create a FastAPI endpoint that receives "
            "a request body and handles errors using HTTPException?"
        )
    },

    "Q21": {
        "question": (
            "How can I retrieve a user by ID "
            "and validate the received ID?"
        ),
        "reformulated": (
            "How can I define a FastAPI endpoint with an integer "
            "user_id path parameter and validate its value?"
        )
    }
}


def generate_answer(question, retrieval_query, retriever):
    """
    Exécute le pipeline RAG en utilisant :
    - question : question originale envoyée au LLM
    - retrieval_query : question utilisée pour rechercher les chunks
    """

    # 1. Recherche documentaire
    results = retriever.search(
        retrieval_query,
        top_k=TOP_K
    )

    # 2. Construction du contexte
    context = build_context(results)

    # 3. Construction du prompt
    # IMPORTANT : on conserve la question originale
    messages = build_prompt(question, context)

    # 4. Appel de Qwen via Ollama
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    data = response.json()

    answer = data["message"]["content"]

    return answer, results


def display_test(label, question, retrieval_query, retriever):

    print("\n" + "=" * 90)
    print(label)
    print("=" * 90)

    print("\nQuestion envoyée au LLM :")
    print(question)

    print("\nQuestion utilisée pour le retrieval :")
    print(retrieval_query)

    answer, results = generate_answer(
        question,
        retrieval_query,
        retriever
    )

    print("\n--- CHUNKS RETROUVES ---")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank       : {rank}")
        print(f"Chunk ID   : {result['chunk_id']}")
        print(f"Document   : {result['document_title']}")
        print(f"Score      : {result['score']:.4f}")

    print("\n--- REPONSE DE QWEN3 ---")
    print(answer)

    return answer, results


def main():

    print("=" * 90)
    print("COMPARAISON DE GENERATION : ORIGINAL VS REFORMULATION")
    print("=" * 90)

    print("\nInitialisation du Semantic Retriever...")

    retriever = SemanticRetriever()

    for query_id, test in TESTS.items():

        question = test["question"]
        reformulated = test["reformulated"]

        print("\n\n" + "#" * 90)
        print(f"QUESTION {query_id}")
        print("#" * 90)

        # TEST A : pipeline original
        answer_a, results_a = display_test(
            "TEST A - PIPELINE ORIGINAL",
            question,
            question,
            retriever
        )

        # TEST B : retrieval avec reformulation
        answer_b, results_b = display_test(
            "TEST B - PIPELINE AVEC REFORMULATION",
            question,
            reformulated,
            retriever
        )

        print("\n" + "-" * 90)
        print(f"COMPARAISON DES REPONSES : {query_id}")
        print("-" * 90)

        print("\nRéponse A :")
        print(answer_a)

        print("\nRéponse B :")
        print(answer_b)

        print("\nComparaison des chunks :")

        ids_a = [r["chunk_id"] for r in results_a]
        ids_b = [r["chunk_id"] for r in results_b]

        print("Chunks originaux :", ids_a)
        print("Chunks reformulés :", ids_b)


if __name__ == "__main__":
    main()
