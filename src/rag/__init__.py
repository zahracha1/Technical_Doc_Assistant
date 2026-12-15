
def build_context(results):
    """
    Transforme les résultats du Semantic Retriever
    en un contexte documentaire structuré pour le LLM.

    Args:
        results (list): Liste des chunks retournés
                        par le retriever.

    Returns:
        str: Contexte documentaire formaté.
    """

    # Vérifier si le retriever a retourné des résultats
    if not results:
        return "Aucun document pertinent n'a été retrouvé."

    context_parts = []

    # Parcourir les chunks récupérés
    for index, result in enumerate(results, start=1):

        chunk_id = result.get("chunk_id", "Unknown")
        document_title = result.get("document_title", "Unknown")
        content = result.get("content", "")

        # Récupérer le nom du fichier depuis les métadonnées
        metadata = result.get("metadata", {})
        filename = metadata.get("filename", "Unknown")

        # Ignorer un résultat sans contenu textuel
        if not content or not content.strip():
            continue

        # Construire une section documentaire
        document_context = f"""
===== DOCUMENT {index} =====

Chunk ID: {chunk_id}
Document: {document_title}
Source: {filename}

Content:
{content.strip()}
"""

        context_parts.append(document_context)

    # Assembler tous les documents en un seul contexte
    if not context_parts:
        return "Aucun contenu documentaire exploitable n'a été retrouvé."

    return "\n".join(context_parts)
