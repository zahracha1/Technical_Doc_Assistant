
from src.rag.rag_pipeline import RAGPipeline


# Initialiser le pipeline une seule fois
rag = RAGPipeline()

# Questions volontairement absentes du corpus
ood_questions = [
    {
        "id": "Q25",
        "question": "How can I deploy a FastAPI application to Kubernetes?"
    },
    {
        "id": "Q26",
        "question": "How can I configure PostgreSQL replication?"
    },
    {
        "id": "Q27",
        "question": "How can I implement OAuth2 authentication in a production application?"
    },
    {
        "id": "Q28",
        "question": "How can I deploy a React application using Docker?"
    },
    {
        "id": "Q29",
        "question": "How can I optimize a MySQL database?"
    },
    {
        "id": "Q30",
        "question": "How can I implement JWT authentication with refresh tokens?"
    }
]


# Tester chaque question
for item in ood_questions:

    print("\n" + "=" * 70)
    print("QUESTION :", item["id"])
    print(item["question"])

    try:
        result = rag.ask(item["question"])

        print("\nREPONSE DU LLM :")
        print(result["answer"])

        print("\nSOURCES RETROUVEES :")

        for source in result["sources"]:
            print(
                source["chunk_id"],
                "| Score :",
                round(source["score"], 4)
            )

    except Exception as error:
        print("\nERREUR :", error)

print("\n========== FIN DES TESTS OOD ==========")
