
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent

JSON_FILE = BASE_DIR / "data" / "processed" / "documents.json"

with open(JSON_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

print("========== TEST EXTRACTION ==========")

print("Nombre total de documents :", len(documents))

for document in documents:

    print("\n----------------------------------")

    print("ID :", document["document_id"])
    print("Titre :", document["title"])
    print("Format :", document["format"])

    content = document["content"]

    print("Type du contenu :", type(content).__name__)
    print("Longueur du contenu :", len(content))

    print("Début du contenu :")
    print(str(content)[:200])

    if document["format"] == "openapi":

        print("Nombre d'endpoints :",
              document["metadata"]["endpoint_count"])

print("\n========== TEST TERMINE ==========")
