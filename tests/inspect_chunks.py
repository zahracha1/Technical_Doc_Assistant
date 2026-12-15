
import json
from pathlib import Path

CHUNKS_PATH = Path("data/processed/chunks.json")


def main():
    if not CHUNKS_PATH.exists():
        print("Fichier chunks.json introuvable.")
        return

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("=" * 70)
    print("INSPECTION DU FICHIER CHUNKS")
    print("=" * 70)

    print("Type de la structure :", type(data).__name__)

    if isinstance(data, dict):
        print("Clés disponibles :", list(data.keys()))

        # Chercher la liste des chunks dans les clés habituelles
        chunks = None

        for key in ["chunks", "documents", "data", "items"]:
            if isinstance(data.get(key), list):
                chunks = data[key]
                print("Liste trouvée dans la clé :", key)
                break

        if chunks is None:
            print("\nStructure non reconnue.")
            print("Exemple du contenu :")
            print(str(data)[:2000])
            return

    elif isinstance(data, list):
        chunks = data

    else:
        print("Format JSON inattendu.")
        return

    print("\nNombre total de chunks :", len(chunks))

    if not chunks:
        print("Aucun chunk trouvé.")
        return

    print("\nChamps du premier chunk :")
    print(list(chunks[0].keys()))

    print("\nPremiers chunks :")

    for chunk in chunks[:10]:
        print("\n" + "-" * 70)
        print("ID :", chunk.get("chunk_id", chunk.get("id", "NON TROUVE")))
        print("Titre :", chunk.get("title", "NON TROUVE"))
        print("Source :", chunk.get("source", "NON TROUVE"))
        print("Contenu :")
        print(str(chunk.get("content", ""))[:700])


if __name__ == "__main__":
    main()
