from pathlib import Path

def load_markdown(file_path: str, document_id: str) -> dict:
    """
    Charge un document Markdown et retourne
    son contenu dans une structure commune.
    """

    path = Path(file_path)

    content = path.read_text(encoding="utf-8")

    return {
        "document_id": document_id,
        "title": path.stem.replace("-", " ").title(),
        "source": str(path),
        "format": "markdown",
        "content": content,
        "metadata": {
            "filename": path.name,
            "extension": path.suffix
        }
    }
