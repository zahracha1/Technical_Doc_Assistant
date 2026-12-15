
def split_into_chunks(
    text: str,
    chunk_size: int = 2000,
    overlap: int = 300
) -> list[str]:
    """
    Divise un texte en chunks de taille maximale
    approximative, en privilégiant les paragraphes.

    chunk_size et overlap sont exprimés en caractères.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size doit être positif")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap doit être positif et inférieur à chunk_size"
        )

    # Séparer le document en paragraphes
    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        # Si un paragraphe dépasse la taille maximale,
        # le découper en morceaux plus petits.
        if len(paragraph) > chunk_size:

            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            start = 0

            while start < len(paragraph):

                end = start + chunk_size
                piece = paragraph[start:end].strip()

                if piece:
                    chunks.append(piece)

                start += chunk_size - overlap

            continue

        # Ajouter le paragraphe au chunk courant
        candidate = (
            current_chunk + "\n\n" + paragraph
            if current_chunk
            else paragraph
        )

        if len(candidate) <= chunk_size:
            current_chunk = candidate

        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

            # Construire le chevauchement avec le texte précédent
            previous_overlap = (
                current_chunk[-overlap:]
                if current_chunk and overlap > 0
                else ""
            )

            current_chunk = (
                previous_overlap + "\n\n" + paragraph
                if previous_overlap
                else paragraph
            )

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks
