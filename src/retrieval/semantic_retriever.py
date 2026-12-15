import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.retrieval.query_expander import synonym_expand  #  ajout

CHUNKS_PATH = Path("data/processed/chunks.json")
MODEL_NAME  = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"  # modèle amélioré


class SemanticRetriever:

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        use_query_expansion: bool = False,    
    ):
        self.use_query_expansion = use_query_expansion

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        print(f"Chunks chargés : {len(self.chunks)}")
        print(f"Chargement du modèle : {MODEL_NAME}")
        self.model = SentenceTransformer(MODEL_NAME)

        self.texts = [f"{chunk['document_title']}\n{chunk['content']}" for chunk in self.chunks]

        print("Génération des embeddings...")
        embeddings = self.model.encode(
            self.texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=64,          # plus rapide
        )
        embeddings = np.asarray(embeddings, dtype="float32")

        dimension     = embeddings.shape[1]
        self.index    = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print(f"Index FAISS prêt. Vecteurs={self.index.ntotal}, dim={dimension}")

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        # Expansion de la query avant embedding
        effective_query = (
            synonym_expand(query)
            if self.use_query_expansion
            else query
        )

        query_embedding = self.model.encode(
            [effective_query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_embedding = np.asarray(query_embedding, dtype="float32")

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, len(self.chunks))
        )

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            results.append({
                "chunk_id"      : chunk["chunk_id"],
                "document_title": chunk["document_title"],
                "source"        : chunk["source"],
                "format"        : chunk["format"],
                "content"       : chunk["content"],
                "score"         : float(score),
                "metadata"      : chunk.get("metadata", {}),
            })

        return results