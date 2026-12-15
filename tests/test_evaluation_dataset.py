
import json
from pathlib import Path


DATASET_PATH = Path("data/evaluation/evaluation_queries.json")


def main():
    print("=" * 60)
    print("VERIFICATION DU DATASET D'EVALUATION")
    print("=" * 60)

    # 1. Vérifier que le fichier existe
    if not DATASET_PATH.exists():
        print("ERREUR : fichier dataset introuvable.")
        return

    # 2. Charger le dataset JSON
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    queries = dataset.get("queries", [])

    # 3. Vérifier le nombre de questions
    print(f"Nombre de questions : {len(queries)}")

    # 4. Vérifier les identifiants
    query_ids = [query["query_id"] for query in queries]

    if len(query_ids) == len(set(query_ids)):
        print("IDs uniques : OK")
    else:
        print("ERREUR : IDs dupliqués")

    # 5. Vérifier les catégories
    categories = {}

    for query in queries:
        category = query["category"]
        categories[category] = categories.get(category, 0) + 1

    print("\nRépartition des catégories :")

    for category, count in categories.items():
        print(f"- {category} : {count}")

    # 6. Vérifier les champs obligatoires
    required_fields = {
        "query_id",
        "category",
        "question",
        "expected_answerable"
    }

    invalid_queries = []

    for query in queries:
        missing_fields = required_fields - query.keys()

        if missing_fields:
            invalid_queries.append(query["query_id"])

    if not invalid_queries:
        print("\nStructure des questions : OK")
    else:
        print("\nQuestions invalides :", invalid_queries)

    # 7. Résultat final
    if (
        len(queries) == 30
        and len(query_ids) == len(set(query_ids))
        and not invalid_queries
    ):
        print("\nDataset valide.")
    else:
        print("\nDataset à corriger.")


if __name__ == "__main__":
    main()
