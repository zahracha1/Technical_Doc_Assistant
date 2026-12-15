
from pathlib import Path
import pymupdf


def load_pdf(file_path: str, document_id: str) -> dict:
    """
    Extrait le texte d'un PDF en conservant
    les numéros de pages.
    """

    path = Path(file_path)

    pages = []
    all_text = []

    with pymupdf.open(path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            pages.append({
                "page_number": page_number,
                "content": text
            })

            all_text.append(text)

    return {
        "document_id": document_id,
        "title": path.stem.replace("-", " ").title(),
        "source": str(path),
        "format": "pdf",
        "content": "\n".join(all_text),
        "metadata": {
            "filename": path.name,
            "page_count": len(pages),
            "pages": pages
        }
    }
