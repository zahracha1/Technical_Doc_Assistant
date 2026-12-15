
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

# Chemin vers les chunks générés 
CHUNKS_PATH = Path("data/processed/chunks.json")

def tokenize(text: str) -> list[str]:
    """
    Transforme un texte en liste de tokens.
    Exemple :
    'How to handle HTTP errors?'
    devient :
    ['how', 'to', 'handle', 'http', 'errors']
    """
    text = text.lower()
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text)


class BM25Retriever:

    def __init__(self, chunks_path: Path = CHUNKS_PATH):

        # Charger les chunks
        with open(chunks_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        # Tokenisation de tous les chunks
        self.tokenized_chunks = [
            tokenize(chunk["content"])
            for chunk in self.chunks
        ]

        # Création de l'index BM25
        self.bm25 = BM25Okapi(self.tokenized_chunks)

        print("Index BM25 créé avec succès.")
        print(f"Nombre de chunks indexés : {len(self.chunks)}")

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        # Tokenisation de la question
        query_tokens = tokenize(query)

        # Calcul des scores BM25
        scores = self.bm25.get_scores(query_tokens)

        # Classement des chunks par score décroissant
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        # Sélection des meilleurs résultats
        results = []

        for index in ranked_indices[:top_k]:

            chunk = self.chunks[index]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "document_title": chunk["document_title"],
                "source": chunk["source"],
                "format": chunk["format"],
                "content": chunk["content"],
                "score": float(scores[index]),
                "metadata": chunk.get("metadata", {})
            })

        return results
