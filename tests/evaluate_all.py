"""
evaluate_all.py — Évalue tous les retrievers sur les 30 queries et compare.
Lance : python evaluate_all.py
"""
import json
import pandas as pd
from pathlib import Path
from src.evaluation.metrics import precision_at_k, reciprocal_rank, ndcg_at_k

JUDGMENTS_PATH = Path("data/evaluation/relevance_judgments_completed.csv")
QUERIES_PATH   = Path("data/evaluation/evaluation_queries.json")


def load_data():
    raw       = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    queries   = raw["queries"]
    judgments = pd.read_csv(JUDGMENTS_PATH)
    return queries, judgments


def evaluate_retriever(name: str, retriever, queries: list, judgments: pd.DataFrame, top_k: int = 3) -> dict:
    mrrs, p3s, ndcgs, recalls = [], [], [], []
    per_query = []

    for q in queries:
        qid      = q["query_id"]
        question = q["question"]
        category = q.get("category", "?")
        results  = retriever.search(question, top_k=top_k)

        qj      = judgments[judgments["query_id"] == qid]
        rel_map = dict(zip(qj["chunk_id"], qj["relevance_score"]))

        retrieved_ids = [r["chunk_id"] for r in results]
        rel_scores    = [rel_map.get(cid, 0) for cid in retrieved_ids]
        all_scores    = list(rel_map.values())

        mrr   = reciprocal_rank(rel_scores)
        p3    = precision_at_k(rel_scores, k=top_k)
        ndcg  = ndcg_at_k(rel_scores, all_scores, k=top_k)
        total_rel = sum(1 for s in all_scores if s >= 2)
        recall = sum(1 for s in rel_scores if s >= 2) / total_rel if total_rel > 0 else None

        mrrs.append(mrr)
        p3s.append(p3)
        ndcgs.append(ndcg if ndcg is not None else 0.0)
        if recall is not None:
            recalls.append(recall)

        per_query.append({
            "query_id": qid, "category": category,
            "mrr": mrr, "p3": p3,
            "top1": retrieved_ids[0] if retrieved_ids else "—"
        })

    return {
        "name"   : name,
        "MRR"    : sum(mrrs)  / len(mrrs),
        "P@3"    : sum(p3s)   / len(p3s),
        "nDCG@3" : sum(ndcgs) / len(ndcgs),
        "Recall@3": sum(recalls) / len(recalls) if recalls else 0.0,
        "per_query": per_query,
    }


def print_summary(results: list):
    print("\n" + "=" * 65)
    print("  COMPARAISON DES RETRIEVERS")
    print("=" * 65)
    print(f"{'Retriever':<35} {'MRR':>7} {'P@3':>7} {'nDCG@3':>8} {'R@3':>7}")
    print("-" * 65)
    baseline = None
    for r in results:
        if baseline is None:
            baseline = r["MRR"]
        delta = r["MRR"] - baseline
        delta_str = f"({delta:+.4f})" if delta != 0 else "  base  "
        print(f"  {r['name']:<33} {r['MRR']:.4f} {r['P@3']:.4f}   {r['nDCG@3']:.4f}  {r['Recall@3']:.4f}  {delta_str}")
    print("=" * 65)


def print_failures(result: dict, label: str):
    print(f"\n── Échecs complets de {label} (MRR=0) ──")
    failures = [q for q in result["per_query"] if q["mrr"] == 0.0]
    if not failures:
        print("  Aucun échec complet ")
    for f in failures:
        print(f"  [{f['query_id']}] ({f['category']})  top1={f['top1']}")


if __name__ == "__main__":
    queries, judgments = load_data()
    print(f"Queries : {len(queries)} | Jugements : {len(judgments)} lignes")

    all_results = []

    # ── Retriever 1 : Semantic ancien (baseline référence)
    # Commente ce bloc si tu veux sauter l'ancien modèle
    print("\n[1/4] Semantic (all-MiniLM-L6-v2) — baseline...")
    from src.retrieval.semantic_retriever import SemanticRetriever
    sem_old = SemanticRetriever(use_query_expansion=False)
    all_results.append(evaluate_retriever("Semantic (nouveau modèle)", sem_old, queries, judgments))

    # ── Retriever 2 : Semantic + Query Expansion
    print("\n[2/4] Semantic + Query Expansion...")
    sem_exp = SemanticRetriever(use_query_expansion=True)
    all_results.append(evaluate_retriever("Semantic + QueryExpansion", sem_exp, queries, judgments))

    # ── Retriever 3 : Hybrid pondéré alpha=0.7
    print("\n[3/4] Hybrid pondéré (alpha=0.7)...")
    from src.retrieval.hybrid_retriever import HybridRetriever
    hyb = HybridRetriever(alpha=0.7, mode="weighted_rrf")
    all_results.append(evaluate_retriever("Hybrid pondéré (α=0.7)", hyb, queries, judgments))

    # ── Retriever 4 : top_k=5 (impact recall)
    print("\n[4/4] Semantic top_k=5...")
    sem_k5 = SemanticRetriever(use_query_expansion=True)
    all_results.append(evaluate_retriever("Semantic + QE (top_k=5)", sem_k5, queries, judgments, top_k=5))

    # ── Affichage
    print_summary(all_results)
    print_failures(all_results[0], "Semantic nouveau modèle")
    print_failures(all_results[1], "Semantic + QueryExpansion")

    # ── Export CSV
    rows = []
    for r in all_results:
        rows.append({
            "retriever": r["name"],
            "MRR": r["MRR"],
            "P@3": r["P@3"],
            "nDCG@3": r["nDCG@3"],
            "Recall@3": r["Recall@3"],
        })
    pd.DataFrame(rows).to_csv("results/evaluation_improved.csv", index=False)
    print("\n Résultats sauvegardés dans results/evaluation_improved.csv")