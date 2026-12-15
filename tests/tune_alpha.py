"""
tune_alpha.py — Cherche le meilleur alpha pour le Hybrid Retriever pondéré.
Lance : python tune_alpha.py
"""
import json
import pandas as pd
from pathlib import Path
from src.retrieval.hybrid_retriever import HybridRetriever
from src.evaluation.metrics import precision_at_k, reciprocal_rank, ndcg_at_k

JUDGMENTS_PATH = Path("data/evaluation/relevance_judgments_completed.csv")
QUERIES_PATH   = Path("data/evaluation/evaluation_queries.json")


def load_data():
    raw       = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    queries   = raw["queries"]          # ← CORRECTION : extraire la liste
    judgments = pd.read_csv(JUDGMENTS_PATH)
    return queries, judgments


def evaluate_alpha(alpha: float, queries: list, judgments: pd.DataFrame) -> dict:
    retriever = HybridRetriever(alpha=alpha, mode="weighted_rrf")
    mrrs, p3s, ndcgs = [], [], []

    for q in queries:
        qid      = q["query_id"]
        question = q["question"]
        results  = retriever.search(question, top_k=3)

        # Jugements pour cette query  (colonne = "relevance_score" dans ton CSV)
        qj      = judgments[judgments["query_id"] == qid]
        rel_map = dict(zip(qj["chunk_id"], qj["relevance_score"]))  # ← nom réel de la colonne

        retrieved_ids = [r["chunk_id"] for r in results]
        rel_scores    = [rel_map.get(cid, 0) for cid in retrieved_ids]
        all_scores    = list(rel_map.values())                       # ← pour ndcg

        mrrs.append(reciprocal_rank(rel_scores))
        p3s.append(precision_at_k(rel_scores, k=3))

        # ndcg_at_k attend : (ranked_relevances, all_relevances, k)
        ndcg = ndcg_at_k(rel_scores, all_scores, k=3)
        ndcgs.append(ndcg if ndcg is not None else 0.0)

    return {
        "alpha" : alpha,
        "MRR"   : sum(mrrs)  / len(mrrs),
        "P@3"   : sum(p3s)   / len(p3s),
        "nDCG@3": sum(ndcgs) / len(ndcgs),
    }


if __name__ == "__main__":
    queries, judgments = load_data()
    print(f"Queries chargées : {len(queries)}")
    print(f"Jugements chargés : {len(judgments)} lignes\n")

    alphas = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    print(f"{'Alpha':>7} | {'MRR':>7} | {'P@3':>7} | {'nDCG@3':>8}")
    print("-" * 42)

    best = None
    results_table = []

    for alpha in alphas:
        metrics = evaluate_alpha(alpha, queries, judgments)
        results_table.append(metrics)
        print(f"  {alpha:.1f}  | {metrics['MRR']:.4f} | {metrics['P@3']:.4f} | {metrics['nDCG@3']:.4f}")
        if best is None or metrics["MRR"] > best["MRR"]:
            best = metrics

    print("-" * 42)
    print(f"\n✅ Meilleur alpha = {best['alpha']}  (MRR={best['MRR']:.4f} | P@3={best['P@3']:.4f} | nDCG@3={best['nDCG@3']:.4f})")
    print(f"\n💡 Interprétation :")
    if best["alpha"] == 1.0:
        print("   BM25 ne contribue pas → reste sur Semantic pur.")
    elif best["alpha"] >= 0.7:
        print(f"   Semantic domine ({best['alpha']*100:.0f}%) mais BM25 aide légèrement sur les termes exacts.")
    else:
        print(f"   Mix équilibré — BM25 et Semantic se complètent bien sur ton corpus.")