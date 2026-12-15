
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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


class TFIDFRetriever:

    def __init__(self, chunks_path: Path = CHUNKS_PATH):

        # 1. Charger les chunks
        with open(chunks_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        # 2. Extraire le contenu textuel des chunks
        documents = [
            chunk["content"]
            for chunk in self.chunks
        ]

        # 3. Créer le vectoriseur TF-IDF
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False
        )

        # 4. Transformer tous les chunks en vecteurs TF-IDF
        self.tfidf_matrix = self.vectorizer.fit_transform(
            documents
        )

        print("Index TF-IDF créé avec succès.")
        print(f"Nombre de chunks indexés : {len(self.chunks)}")
        print(
            f"Taille du vocabulaire : "
            f"{len(self.vectorizer.vocabulary_)}"
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        # 1. Transformer la question en vecteur TF-IDF
        query_vector = self.vectorizer.transform([query])

        # 2. Calculer la similarité cosinus entre la question
        # et tous les chunks
        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        # 3. Classer les chunks par score décroissant
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        # 4. Construire les résultats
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
