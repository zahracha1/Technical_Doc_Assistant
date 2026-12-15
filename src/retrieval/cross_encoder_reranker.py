
from sentence_transformers import CrossEncoder

from src.retrieval.semantic_retriever import SemanticRetriever


# Modèle Cross-Encoder adapté aux textes en anglais
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:

    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        candidate_k: int = 10
    ):
        """
        Initialise le Cross-Encoder.

        semantic_retriever :
            Moteur sémantique utilisé pour récupérer les candidats.

        candidate_k :
            Nombre de candidats à réévaluer.
        """

        self.semantic = semantic_retriever
        self.candidate_k = candidate_k

        print("Chargement du modèle Cross-Encoder...")

        self.model = CrossEncoder(MODEL_NAME)

        print("Cross-Encoder chargé avec succès.")

    def search(
        self,
        query: str,
        top_k: int = 3
    ) -> list[dict]:

        # 1. Récupérer les candidats avec le moteur sémantique
        candidates = self.semantic.search(
            query,
            top_k=self.candidate_k
        )

        if not candidates:
            return []

        # 2. Construire les paires (question, contenu du chunk)
        pairs = [
            (query, candidate["content"])
            for candidate in candidates
        ]

        # 3. Calculer les scores Cross-Encoder
        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        # 4. Associer chaque score à son chunk
        reranked_results = []

        for candidate, score in zip(candidates, scores):

            result = candidate.copy()

            # Conserver le score sémantique initial
            result["semantic_score"] = candidate["score"]

            # Ajouter le score Cross-Encoder
            result["cross_encoder_score"] = float(score)

            # Le score principal devient celui du Cross-Encoder
            result["score"] = float(score)

            reranked_results.append(result)

        # 5. Trier les chunks selon le score Cross-Encoder
        reranked_results.sort(
            key=lambda result: result["cross_encoder_score"],
            reverse=True
        )

        # 6. Retourner les meilleurs chunks
        return reranked_results[:top_k]
