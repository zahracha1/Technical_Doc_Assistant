
import json
from pathlib import Path

from src.preprocessing.text_cleaner import clean_text
from src.preprocessing.chunking import split_into_chunks


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "documents.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"


def process_chunks():

    # Charger les documents extraits
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    all_chunks = []

    for document in documents:

        print(f"\nTraitement : {document['title']}")

        # Nettoyer le contenu
        cleaned_content = clean_text(document["content"])

        # Créer les chunks
        chunks = split_into_chunks(
            cleaned_content,
            chunk_size=2000,
            overlap=300
        )

        # Enregistrer chaque chunk avec ses métadonnées
        for index, chunk_text in enumerate(chunks):

            chunk = {
                "chunk_id": f"{document['document_id']}_CHUNK_{index + 1}",
                "document_id": document["document_id"],
                "document_title": document["title"],
                "source": document["source"],
                "format": document["format"],
                "chunk_index": index,
                "content": chunk_text,
                "metadata": document.get("metadata", {})
            }

            all_chunks.append(chunk)

        print("Nombre de chunks :", len(chunks))

    # Créer le dossier de destination
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder tous les chunks
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== RESULTAT CHUNKING ==========")
    print("Documents traités :", len(documents))
    print("Nombre total de chunks :", len(all_chunks))
    print("Fichier généré :", OUTPUT_FILE)


if __name__ == "__main__":
    process_chunks()
