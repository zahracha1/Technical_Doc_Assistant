
import re


def clean_text(text: str) -> str:
    """
    Nettoie un texte extrait d'un document
    sans supprimer les informations utiles.
    """

    if not isinstance(text, str):
        return ""

    # Uniformiser les retours à la ligne
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Supprimer les caractères nuls
    text = text.replace("\x00", "")

    # Supprimer les espaces en fin de ligne
    text = "\n".join(
        line.rstrip() for line in text.splitlines()
    )

    # Réduire les lignes vides excessives
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Réduire les espaces horizontaux excessifs
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()
