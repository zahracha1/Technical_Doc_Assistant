
from pathlib import Path
from bs4 import BeautifulSoup


def load_html(file_path: str, document_id: str) -> dict:
    """
    Charge un document HTML et extrait son texte.
    """

    path = Path(file_path)

    html_content = path.read_text(encoding="utf-8")

    soup = BeautifulSoup(html_content, "html.parser")

    # Supprimer les éléments non utiles à la documentation
    for element in soup([
        "script",
        "style",
        "nav",
        "footer"
    ]):
        element.decompose()

    # Extraire le titre de la page
    title = soup.title.get_text(strip=True) if soup.title else path.stem

    # Extraire le texte principal
    content = soup.get_text(separator="\n", strip=True)

    return {
        "document_id": document_id,
        "title": title,
        "source": str(path),
        "format": "html",
        "content": content,
        "metadata": {
            "filename": path.name,
            "extension": path.suffix
        }
    }
