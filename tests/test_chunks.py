
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed" / "chunks.json"
)

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("========== TEST CHUNKS ==========")

print("Nombre total de chunks :", len(chunks))

# Vérifier les contenus vides
empty_chunks = [
    chunk for chunk in chunks
    if not chunk["content"].strip()
]

print("Chunks vides :", len(empty_chunks))

# Vérifier les identifiants
chunk_ids = [chunk["chunk_id"] for chunk in chunks]

print("Identifiants uniques :", len(set(chunk_ids)))

# Afficher les 3 premiers chunks
for chunk in chunks[:3]:

    print("\n------------------------------")

    print("Chunk ID :", chunk["chunk_id"])
    print("Document :", chunk["document_title"])
    print("Format :", chunk["format"])
    print("Longueur :", len(chunk["content"]))

    print("Contenu :")
    print(chunk["content"][:500])

print("\n========== TEST TERMINE ==========")
