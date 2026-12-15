import pandas as pd
from pathlib import Path

JUDGMENTS_PATH = Path("data/evaluation/relevance_judgments_completed.csv")
CHUNKS_PATH = Path("data/evaluation/chunks_catalog.csv")


def main():
    judgments = pd.read_csv(JUDGMENTS_PATH)
    chunks = pd.read_csv(CHUNKS_PATH)


    required = {"query_id", "chunk_id", "relevance_score", "expected_answerable"}
    missing_columns = required - set(judgments.columns)
    if missing_columns:
        raise ValueError(f"Colonnes manquantes dans les jugements : {sorted(missing_columns)}")

    # Scores : entiers de 0 à 3, sans valeur manquante.
    scores = pd.to_numeric(judgments["relevance_score"], errors="coerce")
    missing_scores = int(scores.isna().sum())
    invalid_scores = int((~scores.isin([0, 1, 2, 3])).sum())

    # Un seul jugement par paire question/chunk.
    duplicate_pairs = int(judgments.duplicated(["query_id", "chunk_id"]).sum())

    # Vérifier les identifiants de chunks.
    known_chunks = set(chunks["chunk_id"].astype(str))
    unknown_chunks = sorted(set(judgments["chunk_id"].astype(str)) - known_chunks)

    # Vérifier le produit cartésien attendu : chaque question × chaque chunk.
    query_ids = set(judgments["query_id"].astype(str))
    chunk_ids = set(chunks["chunk_id"].astype(str))
    expected_pairs = len(query_ids) * len(chunk_ids)
    actual_pairs = len(judgments)
    missing_pairs = expected_pairs - judgments.drop_duplicates(
        ["query_id", "chunk_id"]
    ).shape[0]

    # Vérifier les questions non répondables : tous les scores doivent être 0
    # uniquement si expected_answerable=False est bien défini dans le fichier.
    out_rows = judgments[judgments["expected_answerable"].astype(str).str.lower().isin(
        ["false", "0", "no"]
    )]
    nonzero_out_rows = int((pd.to_numeric(out_rows["relevance_score"], errors="coerce") > 0).sum())

    print("=== VALIDATION DE LA GRILLE ===")
    print(f"Lignes : {len(judgments)}")
    print(f"Questions : {judgments['query_id'].nunique()}")
    print(f"Chunks : {chunks['chunk_id'].nunique()}")
    print(f"Scores manquants : {missing_scores}")
    print(f"Scores invalides : {invalid_scores}")
    print(f"Doublons question/chunk : {duplicate_pairs}")
    print(f"Chunks inconnus : {len(unknown_chunks)}")
    print(f"Paires manquantes : {missing_pairs}")
    print(f"Lignes out_of_corpus avec score > 0 : {nonzero_out_rows}")
    print("\nRépartition des scores :")
    print(scores.value_counts().sort_index().to_string())

    ok = (
        missing_scores == 0
        and invalid_scores == 0
        and duplicate_pairs == 0
        and not unknown_chunks
        and missing_pairs == 0
        and nonzero_out_rows == 0
        and actual_pairs == expected_pairs
    )
    print("\nRésultat :", "GRILLE STRUCTURELLEMENT VALIDE" if ok else "CORRECTIONS NÉCESSAIRES")
    if not ok:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
