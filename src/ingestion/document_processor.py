
import json

from pathlib import Path

from src.ingestion.markdown_loader import load_markdown
from src.ingestion.html_loader import load_html
from src.ingestion.openapi_loader import load_openapi
from src.ingestion.pdf_loader import load_pdf


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "documents.json"


def process_documents():

    documents = []

    # Parcourir tous les fichiers du corpus
    supported_extensions = {
        ".md",
        ".html",
        ".pdf",
        ".yaml",
        ".yml",
        ".json"
    }

    files = [
        file for file in RAW_DIR.rglob("*")
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    ]

    print(f"Nombre de fichiers détectés : {len(files)}")

    for file in files:

        extension = file.suffix.lower()

        # Identifiant basé sur le chemin relatif
        relative_path = file.relative_to(RAW_DIR)
        document_id = relative_path.as_posix().replace("/", "_")
        document_id = document_id.replace(".", "_").upper()

        try:

            if extension == ".md":
                document = load_markdown(
                    str(file), document_id
                )

            elif extension == ".html":
                document = load_html(
                    str(file), document_id
                )

            elif extension == ".pdf":
                document = load_pdf(
                    str(file), document_id
                )

            elif extension in [".yaml", ".yml", ".json"]:
                document = load_openapi(
                    str(file), document_id
                )

            else:
                continue

            documents.append(document)

            print(f"[OK] {file.name} extrait")

        except Exception as error:

            print(f"[ERREUR] {file.name} : {error}")

    # Créer le dossier de sortie s'il n'existe pas
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Enregistrer les documents au format JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n= RESULTAT =")
    print("Documents extraits :", len(documents))
    print("Fichier de sortie :", OUTPUT_FILE)


if __name__ == "__main__":
    process_documents()
