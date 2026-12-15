
import csv
import json
from pathlib import Path

CHUNKS_PATH = Path("data/processed/chunks.json")
QUERIES_PATH = Path("data/evaluation/evaluation_queries.json")
OUTPUT_DIR = Path("data/evaluation")

def main():
    if not CHUNKS_PATH.exists():
        print(f"Fichier introuvable : {CHUNKS_PATH}")
        return

    if not QUERIES_PATH.exists():
        print(f"Fichier introuvable : {QUERIES_PATH}")
        return

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Le dataset contient les questions dans la clé "queries".
    queries = dataset["queries"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Catalogue des chunks : permet de lire leur contenu dans Excel.
    catalog_path = OUTPUT_DIR / "chunks_catalog.csv"

    with open(catalog_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "chunk_id",
                "document_title",
                "source",
                "format",
                "chunk_index",
                "content",
            ],
        )
        writer.writeheader()

        for chunk in chunks:
            writer.writerow({
                "chunk_id": chunk.get("chunk_id", ""),
                "document_title": chunk.get("document_title", ""),
                "source": chunk.get("source", ""),
                "format": chunk.get("format", ""),
                "chunk_index": chunk.get("chunk_index", ""),
                "content": chunk.get("content", ""),
            })

    # 2. Grille : une ligne par combinaison question/chunk.
    judgments_path = OUTPUT_DIR / "relevance_judgments.csv"

    with open(judgments_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query_id",
                "question",
                "category",
                "expected_answerable",
                "chunk_id",
                "document_title",
                "relevance_score",
                "comment",
            ],
        )
        writer.writeheader()

        for query in queries:
            for chunk in chunks:
                writer.writerow({
                    "query_id": query.get("query_id", ""),
                    "question": query.get("question", ""),
                    "category": query.get("category", ""),
                    "expected_answerable": query.get("expected_answerable", ""),
                    "chunk_id": chunk.get("chunk_id", ""),
                    "document_title": chunk.get("document_title", ""),
                    "relevance_score": "",
                    "comment": "",
                })

    print("=" * 60)
    print("PRÉPARATION DE L'ÉVALUATION TERMINÉE")
    print("=" * 60)
    print(f"Questions : {len(queries)}")
    print(f"Chunks : {len(chunks)}")
    print(f"Lignes d'évaluation : {len(queries) * len(chunks)}")
    print(f"\nFichier catalogue : {catalog_path}")
    print(f"Grille à compléter : {judgments_path}")


if __name__ == "__main__":
    main()
