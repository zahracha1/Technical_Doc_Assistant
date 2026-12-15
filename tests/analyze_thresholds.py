
from pathlib import Path

import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Chargement des résultats précédents
# --------------------------------------------------

INPUT_PATH = Path("results/semantic_score_analysis.csv")
OUTPUT_PATH = Path("results/threshold_sweep.csv")

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "expected_answerable",
    "max_similarity_score"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Colonnes manquantes : {missing}")

# Conversion des valeurs en booléens
def convert_to_bool(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }

y_true = df["expected_answerable"].apply(
    convert_to_bool
).to_numpy()

scores = df["max_similarity_score"].astype(float).to_numpy()

print("Nombre de questions :", len(df))
print("Questions répondables :", sum(y_true))
print("Questions hors documentation :", sum(~y_true))


# --------------------------------------------------
# 2. Fonction de calcul des métriques
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    tp = np.sum(y_true & y_pred)
    tn = np.sum(~y_true & ~y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (tp + tn) / len(y_true)

    balanced_accuracy = (
        recall + specificity
    ) / 2

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy
    }


# --------------------------------------------------
# 3. Tester plusieurs seuils
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.10, 0.851, 0.01),
    2
)

results = []

for threshold in thresholds:

    # Score >= seuil : question considérée répondable
    y_pred = scores >= threshold

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    results.append({
        "threshold": threshold,
        **metrics
    })


# --------------------------------------------------
# 4. Sauvegarder les résultats
# --------------------------------------------------

results_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nFichier généré :", OUTPUT_PATH)


# --------------------------------------------------
# 5. Afficher les meilleurs seuils selon F1
# --------------------------------------------------

print("\n=== TOP 10 DES SEUILS SELON F1 ===")

top_results = results_df.sort_values(
    by=["f1", "balanced_accuracy"],
    ascending=False
).head(10)

print(
    top_results.round(4).to_string(index=False)
)


# --------------------------------------------------
# 6. Examiner quelques seuils particuliers
# --------------------------------------------------

print("\n=== COMPARAISON DE SEUILS ===")

selected_thresholds = [0.30, 0.40, 0.50, 0.60]

for threshold in selected_thresholds:

    y_pred = scores >= threshold

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    print(f"\nSeuil : {threshold:.2f}")

    for metric, value in metrics.items():
        print(f"{metric:20s}: {value}")
