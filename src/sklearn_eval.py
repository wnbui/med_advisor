from __future__ import annotations
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, classification_report


# Dataset loading

def load_kaggle_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load Kaggle dataset.csv and convert to:
      X: (n_samples, n_symptoms) binary matrix
      y: (n_samples,) disease labels
      symptom_names: list of symptom strings
    """
    df = pd.read_csv(csv_path)

    sym_cols = [c for c in df.columns if c.lower().startswith("symptom")]
    if "Disease" not in df.columns:
        raise ValueError("Expected a 'Disease' column in dataset.csv")

    rows_symptoms = []

    # Extract symptoms per row
    for _, row in df.iterrows():
        case_syms = set()
        for col in sym_cols:
            val = row[col]
            if isinstance(val, str):
                clean = val.strip().lower().replace(" ", "_")
                if clean and clean not in ("nan", "none"):
                    case_syms.add(clean)
        rows_symptoms.append(sorted(case_syms))

    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(rows_symptoms)
    y = df["Disease"].values
    symptom_names = list(mlb.classes_)

    return X, y, symptom_names


# BernoulliNB evaluation

def evaluate_model(X: np.ndarray, y: np.ndarray) -> None:
    """
    Train/test split and evaluate BernoulliNB.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nDataset Summary")
    print("-------------------------------------")
    print(f"Train size: {X_train.shape[0]}")
    print(f"Test size:  {X_test.shape[0]}")
    print()

    # Bernoulli Naive Bayes
    nb = BernoulliNB(alpha=1.0)
    nb.fit(X_train, y_train)
    y_pred = nb.predict(X_test)

    print("=== Bernoulli Naive Bayes Evaluation ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))
    print("-------------------------------------\n")

def main():
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "data_external" / "dataset.csv"

    if not csv_path.exists():
        raise SystemExit(f"Error: {csv_path} not found. Please place Kaggle dataset.csv in data_external/.")

    print(f"\nLoading Kaggle dataset from: {csv_path}")
    X, y, symptom_names = load_kaggle_dataset(csv_path)
    print(f"Loaded {X.shape[0]} samples with {len(symptom_names)} symptoms.")
    print()

    evaluate_model(X, y)


if __name__ == "__main__":
    main()
