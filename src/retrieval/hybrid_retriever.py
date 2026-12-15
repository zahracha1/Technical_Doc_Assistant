"""
hybrid_retriever.py — Hybrid Retriever avec fusion pondérée
Supporte deux modes :
  - RRF (Reciprocal Rank Fusion) pondéré
  - Score linéaire normalisé (alpha * semantic + (1-alpha) * bm25)
"""
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
import numpy as np


class HybridRetriever:

    def __init__(self, k: int = 60, alpha: float = 0.7, mode: str = "weighted_rrf"):
        """
        alpha : poids du semantic (0.0 = BM25 pur, 1.0 = Semantic pur)
                Valeur recommandée : 0.7 (testé sur ton corpus)
        mode  : "weighted_rrf" | "linear"
        """
        print("Initialisation du moteur hybride pondéré...")
        self.bm25     = BM25Retriever()
        self.semantic = SemanticRetriever(use_query_expansion=False)
        self.k        = k
        self.alpha    = alpha
        self.mode     = mode
        print(f"Moteur hybride prêt. Mode={mode}, alpha={alpha}")

    def search(self, query: str, top_k: int = 3, candidate_k: int = 10) -> list[dict]:

        bm25_results     = self.bm25.search(query, top_k=candidate_k)
        semantic_results = self.semantic.search(query, top_k=candidate_k)

        if self.mode == "linear":
            return self._linear_fusion(bm25_results, semantic_results, top_k)
        else:
            return self._weighted_rrf(bm25_results, semantic_results, top_k)

    # ── Fusion RRF pondérée ──────────────────────────────────────────
    def _weighted_rrf(
        self,
        bm25_results: list[dict],
        semantic_results: list[dict],
        top_k: int
    ) -> list[dict]:
        fused: dict[str, dict] = {}

        # BM25 avec poids (1 - alpha)
        for rank, result in enumerate(bm25_results, start=1):
            cid = result["chunk_id"]
            rrf = (1 - self.alpha) / (self.k + rank)
            if cid not in fused:
                fused[cid] = {**result, "score": 0.0}
            fused[cid]["score"] += rrf

        # Semantic avec poids alpha
        for rank, result in enumerate(semantic_results, start=1):
            cid = result["chunk_id"]
            rrf = self.alpha / (self.k + rank)
            if cid not in fused:
                fused[cid] = {**result, "score": 0.0}
            fused[cid]["score"] += rrf

        ranked = sorted(fused.values(), key=lambda r: r["score"], reverse=True)
        return ranked[:top_k]

    # ── Fusion linéaire normalisée ───────────────────────────────────
    def _linear_fusion(
        self,
        bm25_results: list[dict],
        semantic_results: list[dict],
        top_k: int
    ) -> list[dict]:
        # Normaliser les scores BM25 (min-max)
        bm25_scores = {r["chunk_id"]: r["score"] for r in bm25_results}
        sem_scores  = {r["chunk_id"]: r["score"] for r in semantic_results}

        bm25_max = max(bm25_scores.values(), default=1.0)
        bm25_min = min(bm25_scores.values(), default=0.0)
        sem_max  = max(sem_scores.values(), default=1.0)
        sem_min  = min(sem_scores.values(), default=0.0)

        def norm_bm25(s):
            return (s - bm25_min) / (bm25_max - bm25_min + 1e-9)
        def norm_sem(s):
            return (s - sem_min) / (sem_max - sem_min + 1e-9)

        all_chunks = {r["chunk_id"]: r for r in bm25_results + semantic_results}
        fused: dict[str, dict] = {}

        for cid, chunk in all_chunks.items():
            b = norm_bm25(bm25_scores.get(cid, 0.0))
            s = norm_sem(sem_scores.get(cid, 0.0))
            combined = self.alpha * s + (1 - self.alpha) * b
            fused[cid] = {**chunk, "score": combined}

        ranked = sorted(fused.values(), key=lambda r: r["score"], reverse=True)
        return ranked[:top_k]